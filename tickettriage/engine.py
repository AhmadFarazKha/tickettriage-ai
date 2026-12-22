"""Triage engine: category, urgency, sentiment, SLA routing, KB retrieval,
citation-grounded draft reply, confidence and human-review flag."""
from __future__ import annotations

import re
import time
from collections import Counter

from .data import KB_ARTICLES, generate_tickets, train_test_split
from .nlp import NaiveBayesClassifier, TfidfRetriever, tokenize

URGENCY_BANDS = ("low", "medium", "high", "critical")
SLA = {  # band -> (first-response target, queue suffix)
    "critical": ("15 minutes", "on-call"),
    "high": ("1 hour", "priority"),
    "medium": ("4 hours", "standard"),
    "low": ("1 business day", "standard"),
}
# Lexicon signals: phrase -> weight. Transparent and auditable by design.
URGENCY_SIGNALS = {
    "outage": 45, "completely down": 45, "service is down": 45, "system is down": 45,
    "production is down": 50, "emergency": 40, "critical": 35, "escalat": 30,
    "immediat": 22, "urgent": 20, "deadline": 20, "blocking": 15, "blocked": 15,
    "losing customers": 30, "all users": 25, "refund": 8, "charged twice": 10,
    "duplicate": 8, "locked": 12, "cannot log in": 12, "cannot sign in": 12,
    "damaged": 10, "broken": 10, "crash": 12, "today": 10, "tomorrow": 8,
    "soon": 14, "affecting my work": 12, "becoming a problem": 14, "within a day": 14,
    "no rush": -20, "low priority": -20, "whenever": -12, "just for information": -15,
    "suggestion": -8, "feedback": -6, "feature request": -8,
}
NEGATIVE_WORDS = frozenset("angry frustrated terrible awful worst broken damaged failed failing crash "
                           "crashes locked suspended delayed late wrong missing lost urgent emergency "
                           "disappointed unhappy annoyed problem error".split())
POSITIVE_WORDS = frozenset("thanks thank great excellent happy pleased love good helpful clearer "
                           "appreciate suggestion feedback".split())
VIP_WORDS = ("vip", "enterprise customer", "key account", "premium customer")


def urgency_score(text: str) -> tuple[int, list[str]]:
    lowered = f" {(text or '').lower()} "
    score, hits = 10, []
    for phrase, weight in URGENCY_SIGNALS.items():
        if phrase in lowered:
            score += weight
            hits.append(phrase)
    if any(v in lowered for v in VIP_WORDS):
        score += 15
        hits.append("vip")
    if text.count("!") >= 2:
        score += 5
        hits.append("exclamation")
    return max(0, min(100, score)), hits


def urgency_band(score: int) -> str:
    if score >= 70:
        return "critical"
    if score >= 45:
        return "high"
    if score >= 22:
        return "medium"
    return "low"


def sentiment(text: str) -> tuple[str, float]:
    tokens = tokenize(text, keep_stopwords=True)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    score = 0.0 if total == 0 else round((pos - neg) / total, 3)
    label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
    return label, score


def queue_for(category: str, band: str) -> str:
    if band == "critical":
        return "on-call-escalations"
    return f"{category}-{SLA[band][1]}"


def build_draft(subject: str, article, category: str, needs_review: bool) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", article.body.strip())
    core = " ".join(sentences[:2])
    lines = [
        "Hello,",
        "",
        f"Thank you for contacting us about \"{subject.strip() or 'your request'}\". "
        f"Based on our help article \"{article.title}\" [{article.id}], here is what to do:",
        "",
        core,
        "",
        f"If that does not resolve it, reply to this ticket and a {category} specialist will pick it up. "
        f"(Source: {article.title} [{article.id}])",
        "",
        "Best regards,",
        "Support Team",
    ]
    if needs_review:
        lines.insert(0, "[DRAFT - human review required before sending]")
    return "\n".join(lines)


class TriageEngine:
    def __init__(self):
        tickets = generate_tickets()
        train, _ = train_test_split(tickets)
        self.classifier = NaiveBayesClassifier().fit(
            [f"{t.subject} {t.body}" for t in train], [t.category for t in train])
        self.kb = {a.id: a for a in KB_ARTICLES}
        self.retriever = TfidfRetriever().fit(
            [a.id for a in KB_ARTICLES], [f"{a.title} {a.body}" for a in KB_ARTICLES])
        self.processed = 0
        self.by_category: Counter = Counter()
        self.by_band: Counter = Counter()
        self.review_count = 0

    def triage(self, subject: str, body: str) -> dict:
        subject, body = (subject or "").strip(), (body or "").strip()
        if not subject and not body:
            raise ValueError("subject or body is required")
        start = time.perf_counter()
        text = f"{subject} {body}"
        category, confidence, proba = self.classifier.predict(text)
        score, signals = urgency_score(text)
        band = urgency_band(score)
        sent_label, sent_score = sentiment(text)
        retrieved = [
            {"id": doc_id, "title": self.kb[doc_id].title,
             "category": self.kb[doc_id].category, "score": round(s, 4)}
            for doc_id, s in self.retriever.search(text, top_k=3)
        ]
        top_article = self.kb[retrieved[0]["id"]] if retrieved else KB_ARTICLES[0]
        needs_review = bool(confidence < 0.60 or band in ("high", "critical")
                            or (retrieved and retrieved[0]["score"] < 0.08))
        draft = build_draft(subject, top_article, category, needs_review)
        self.processed += 1
        self.by_category[category] += 1
        self.by_band[band] += 1
        self.review_count += int(needs_review)
        return {
            "subject": subject, "category": category,
            "confidence": round(float(confidence), 4),
            "category_probabilities": {k: round(float(v), 4) for k, v in sorted(proba.items())},
            "urgency_score": score, "urgency_band": band, "urgency_signals": signals,
            "sentiment": sent_label, "sentiment_score": sent_score,
            "sla_first_response": SLA[band][0], "queue": queue_for(category, band),
            "retrieved_kb": retrieved,
            "citations": [r["id"] for r in retrieved],
            "draft_reply": draft,
            "human_review_required": needs_review,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
        }

    def stats(self) -> dict:
        return {
            "processed": self.processed,
            "by_category": dict(sorted(self.by_category.items())),
            "by_urgency_band": dict(sorted(self.by_band.items())),
            "human_review_count": self.review_count,
            "human_review_rate": round(self.review_count / self.processed, 4) if self.processed else 0.0,
            "kb_articles": len(self.kb),
            "categories": list(self.classifier.classes),
        }
