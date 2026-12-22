"""Real unittest suite: classifier, retrieval, urgency, SLA, draft, API, eval."""
import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tickettriage.data import (CATEGORIES, KB_ARTICLES, RETRIEVAL_QUERIES,
                               generate_tickets, train_test_split)
from tickettriage.engine import (TriageEngine, build_draft, queue_for, sentiment,
                                 urgency_band, urgency_score)
from tickettriage.evaluate import confusion, macro_f1, run_evaluation
from tickettriage.nlp import NaiveBayesClassifier, TfidfRetriever, tokenize
from tickettriage.server import handle_health, handle_stats, handle_triage, serve


class TestData(unittest.TestCase):
    def test_dataset_size(self):
        self.assertGreaterEqual(len(generate_tickets()), 120)

    def test_all_categories_present(self):
        self.assertEqual({t.category for t in generate_tickets()}, set(CATEGORIES))

    def test_kb_size_and_unique_ids(self):
        self.assertGreaterEqual(len(KB_ARTICLES), 18)
        self.assertEqual(len({a.id for a in KB_ARTICLES}), len(KB_ARTICLES))

    def test_split_is_stratified_and_disjoint_sizes(self):
        train, test = train_test_split(generate_tickets())
        self.assertEqual(len(train) + len(test), len(generate_tickets()))
        self.assertEqual({t.category for t in test}, set(CATEGORIES))

    def test_deterministic_generation(self):
        self.assertEqual(generate_tickets(), generate_tickets())


class TestNLP(unittest.TestCase):
    def test_tokenize_lowercases_and_strips_stopwords(self):
        self.assertIn("refund", tokenize("Please REFUND the payment"))

    def test_tokenize_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])

    def test_classifier_learns(self):
        clf = NaiveBayesClassifier().fit(
            ["refund charge invoice", "crash error bug", "parcel delivery tracking"],
            ["billing", "technical", "shipping"])
        label, conf, _ = clf.predict("invoice refund please")
        self.assertEqual(label, "billing")
        self.assertGreater(conf, 0.5)

    def test_classifier_probabilities_sum_to_one(self):
        clf = NaiveBayesClassifier().fit(["apple banana", "cat dog"], ["x", "y"])
        self.assertAlmostEqual(sum(clf.predict_proba("apple cat").values()), 1.0, places=6)

    def test_classifier_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict("hello")

    def test_classifier_bad_fit_raises(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit([], [])

    def test_retriever_ranks_relevant_first(self):
        r = TfidfRetriever().fit(["d1", "d2"], ["refund duplicate charge invoice",
                                                "parcel tracking delivery shipment"])
        self.assertEqual(r.search("duplicate charge refund")[0][0], "d1")

    def test_retriever_top_k_respected(self):
        r = TfidfRetriever().fit(["a", "b", "c"], ["one", "two", "three"])
        self.assertEqual(len(r.search("one", top_k=2)), 2)

    def test_retriever_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            TfidfRetriever().search("x")


class TestUrgencySentimentRouting(unittest.TestCase):
    def test_outage_is_critical(self):
        score, hits = urgency_score("Critical outage, production is down, escalate immediately")
        self.assertEqual(urgency_band(score), "critical")
        self.assertIn("outage", hits)

    def test_no_rush_is_low(self):
        score, _ = urgency_score("Question about pricing. No rush at all, low priority.")
        self.assertEqual(urgency_band(score), "low")

    def test_urgent_deadline_is_high_or_above(self):
        score, _ = urgency_score("Urgent, deadline tomorrow, whole team blocked")
        self.assertIn(urgency_band(score), ("high", "critical"))

    def test_score_clamped(self):
        score, _ = urgency_score("emergency critical outage urgent immediately escalate " * 5)
        self.assertLessEqual(score, 100)

    def test_band_boundaries(self):
        self.assertEqual(urgency_band(0), "low")
        self.assertEqual(urgency_band(22), "medium")
        self.assertEqual(urgency_band(45), "high")
        self.assertEqual(urgency_band(70), "critical")

    def test_sentiment_negative(self):
        self.assertEqual(sentiment("terrible, broken, frustrated and angry")[0], "negative")

    def test_sentiment_positive(self):
        self.assertEqual(sentiment("thanks, great and helpful")[0], "positive")

    def test_sentiment_neutral(self):
        self.assertEqual(sentiment("the invoice is attached")[0], "neutral")

    def test_critical_routes_to_oncall(self):
        self.assertEqual(queue_for("billing", "critical"), "on-call-escalations")

    def test_standard_queue_naming(self):
        self.assertEqual(queue_for("shipping", "low"), "shipping-standard")
        self.assertEqual(queue_for("account", "high"), "account-priority")


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TriageEngine()

    def test_billing_ticket(self):
        r = self.engine.triage("Charged twice", "I was charged twice, please refund the duplicate payment")
        self.assertEqual(r["category"], "billing")

    def test_technical_ticket(self):
        r = self.engine.triage("App crashes", "The app crashes and freezes with an error code on startup")
        self.assertEqual(r["category"], "technical")

    def test_shipping_ticket(self):
        r = self.engine.triage("Parcel late", "Tracking shows no movement, delivery delayed, where is my parcel")
        self.assertEqual(r["category"], "shipping")

    def test_result_shape(self):
        r = self.engine.triage("Help", "I forgot my password and cannot log in")
        for key in ("category", "confidence", "urgency_band", "sentiment", "sla_first_response",
                    "queue", "retrieved_kb", "citations", "draft_reply", "human_review_required"):
            self.assertIn(key, r)

    def test_retrieved_three_with_citations(self):
        r = self.engine.triage("Refund", "duplicate charge refund please")
        self.assertEqual(len(r["retrieved_kb"]), 3)
        self.assertEqual(r["citations"], [k["id"] for k in r["retrieved_kb"]])

    def test_draft_cites_top_article(self):
        r = self.engine.triage("Refund", "duplicate charge refund please")
        self.assertIn(f"[{r['citations'][0]}]", r["draft_reply"])

    def test_urgent_requires_review(self):
        r = self.engine.triage("Outage", "Critical outage, service is completely down, escalate immediately")
        self.assertTrue(r["human_review_required"])
        self.assertIn("human review required", r["draft_reply"])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            self.engine.triage("", "")

    def test_stats_count(self):
        engine = TriageEngine()
        engine.triage("Refund", "duplicate charge")
        stats = engine.stats()
        self.assertEqual(stats["processed"], 1)
        self.assertEqual(stats["kb_articles"], len(KB_ARTICLES))

    def test_draft_builder_review_banner(self):
        draft = build_draft("Hi", KB_ARTICLES[0], "billing", needs_review=True)
        self.assertTrue(draft.startswith("[DRAFT"))
        self.assertIn("[KB-01]", draft)


class TestAPIHandlers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TriageEngine()

    def test_health(self):
        status, payload = handle_health(self.engine)
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")

    def test_stats_handler(self):
        status, payload = handle_stats(self.engine)
        self.assertEqual(status, 200)
        self.assertIn("processed", payload)

    def test_triage_handler_ok(self):
        status, payload = handle_triage(
            {"subject": "Refund", "body": "charged twice, duplicate payment"}, self.engine)
        self.assertEqual(status, 200)
        self.assertEqual(payload["category"], "billing")

    def test_triage_handler_rejects_non_dict(self):
        self.assertEqual(handle_triage("nope", self.engine)[0], 400)

    def test_triage_handler_rejects_empty(self):
        self.assertEqual(handle_triage({"subject": "", "body": ""}, self.engine)[0], 400)

    def test_triage_handler_rejects_non_string(self):
        self.assertEqual(handle_triage({"subject": 5, "body": "x"}, self.engine)[0], 400)

    def test_triage_handler_rejects_oversize(self):
        self.assertEqual(handle_triage({"subject": "x" * 501, "body": "y"}, self.engine)[0], 413)


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_evaluation()

    def test_accuracy_reasonable(self):
        self.assertGreaterEqual(self.report["category_accuracy"], 0.8)

    def test_macro_f1_range(self):
        self.assertTrue(0.0 <= self.report["category_macro_f1"] <= 1.0)

    def test_recall_at_3(self):
        self.assertGreaterEqual(self.report["retrieval_recall_at_3"], 0.8)
        self.assertEqual(self.report["retrieval_queries"], len(RETRIEVAL_QUERIES))

    def test_latency_measured_positive(self):
        self.assertGreater(self.report["latency_ms_per_ticket_mean"], 0)

    def test_confusion_rows_sum_to_test_size(self):
        total = sum(sum(row.values()) for row in self.report["confusion_matrix"].values())
        self.assertEqual(total, self.report["dataset"]["test"])

    def test_macro_f1_perfect_matrix(self):
        matrix = confusion(["a", "b"], ["a", "b"], ["a", "b"])
        self.assertEqual(macro_f1(matrix, ["a", "b"]), 1.0)


class TestLiveServer(unittest.TestCase):
    def test_server_serves_ui_health_and_triage(self):
        httpd = serve("127.0.0.1", 0)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertIn("TicketTriage AI", resp.read().decode())
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(json.load(resp)["status"], "ok")
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/triage",
                data=json.dumps({"subject": "Charged twice",
                                 "body": "duplicate payment, refund please"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as resp:
                payload = json.load(resp)
            self.assertEqual(payload["category"], "billing")
            self.assertTrue(payload["citations"])
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
