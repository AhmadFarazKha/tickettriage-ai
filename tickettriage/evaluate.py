"""Held-out evaluation: category, urgency band, retrieval, latency, review rate."""
from __future__ import annotations

import statistics
import time
from collections import Counter

from .data import CATEGORIES, KB_ARTICLES, RETRIEVAL_QUERIES, generate_tickets, train_test_split
from .engine import URGENCY_BANDS, TriageEngine


def confusion(labels_true, labels_pred, classes) -> dict:
    matrix = {a: {b: 0 for b in classes} for a in classes}
    for true, pred in zip(labels_true, labels_pred):
        matrix[true][pred] += 1
    return matrix


def macro_f1(matrix: dict, classes) -> float:
    f1s = []
    for cls in classes:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in classes if other != cls)
        fn = sum(matrix[cls][other] for other in classes if other != cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def run_evaluation(engine: TriageEngine | None = None) -> dict:
    engine = engine or TriageEngine()
    tickets = generate_tickets()
    train, test = train_test_split(tickets)
    y_true, y_pred, u_true, u_pred, failures, latencies, reviews = [], [], [], [], [], [], 0
    for ticket in test:
        start = time.perf_counter()
        result = engine.triage(ticket.subject, ticket.body)
        latencies.append((time.perf_counter() - start) * 1000)
        y_true.append(ticket.category); y_pred.append(result["category"])
        u_true.append(ticket.urgency); u_pred.append(result["urgency_band"])
        reviews += int(result["human_review_required"])
        if result["category"] != ticket.category or result["urgency_band"] != ticket.urgency:
            failures.append({
                "subject": ticket.subject, "true_category": ticket.category,
                "predicted_category": result["category"], "confidence": result["confidence"],
                "true_urgency": ticket.urgency, "predicted_urgency": result["urgency_band"],
            })
    matrix = confusion(y_true, y_pred, CATEGORIES)
    hits = sum(1 for query, expected in RETRIEVAL_QUERIES
               if expected in [doc for doc, _ in engine.retriever.search(query, top_k=3)])
    return {
        "dataset": {"total_tickets": len(tickets), "train": len(train), "test": len(test),
                    "kb_articles": len(KB_ARTICLES), "synthetic": True,
                    "categories": list(CATEGORIES)},
        "category_accuracy": round(sum(a == b for a, b in zip(y_true, y_pred)) / len(test), 4),
        "category_macro_f1": macro_f1(matrix, CATEGORIES),
        "urgency_band_accuracy": round(sum(a == b for a, b in zip(u_true, u_pred)) / len(test), 4),
        "retrieval_recall_at_3": round(hits / len(RETRIEVAL_QUERIES), 4),
        "retrieval_queries": len(RETRIEVAL_QUERIES),
        "latency_ms_per_ticket_mean": round(statistics.mean(latencies), 3),
        "latency_ms_per_ticket_median": round(statistics.median(latencies), 3),
        "human_review_rate": round(reviews / len(test), 4),
        "confusion_matrix": matrix,
        "urgency_true_counts": dict(Counter(u_true)),
        "urgency_pred_counts": dict(Counter(u_pred)),
        "category_test_counts": dict(Counter(y_true)),
        "failure_cases": failures,
        "honest_note": "Synthetic template-generated tickets; metrics measure the pipeline on "
                       "held-out synthetic data, not real customer traffic.",
    }
