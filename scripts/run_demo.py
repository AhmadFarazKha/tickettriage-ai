#!/usr/bin/env python3
"""Run the held-out evaluation and write real outputs/ artefacts.

Usage: python scripts/run_demo.py
Writes eval_report.json/.md, confusion + category/urgency charts,
cli_output.png and sample_triage_outputs.json — all from real numbers.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tickettriage.charts import category_urgency_chart, cli_output_chart, confusion_chart
from tickettriage.engine import TriageEngine
from tickettriage.evaluate import run_evaluation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

SAMPLES = [
    ("Charged twice for invoice INV-2041",
     "I was charged twice on my card and need a refund of the duplicate payment urgently."),
    ("App crashes on startup",
     "Critical outage: the service is completely down for all users right now, production is down, escalate immediately."),
    ("Forgot password, cannot log in",
     "I forgot my password and the reset email never arrives. Please look into this soon."),
    ("Where is my parcel?",
     "Tracking shows no movement for five days and delivery is late. No rush at all."),
    ("Question about pricing plans",
     "What is the difference between the Starter and Growth pricing plans for a small team? Whenever you get a chance."),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    engine = TriageEngine()
    report = run_evaluation(engine)
    samples = [engine.triage(subject, body) for subject, body in SAMPLES]

    (OUT / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "sample_triage_outputs.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    confusion_chart(report, OUT / "confusion_matrix.png")
    category_urgency_chart(report, OUT / "category_urgency_chart.png")
    cli_output_chart(report, samples[0], OUT / "cli_output.png")

    d = report["dataset"]
    md = f"""# TicketTriage AI — evaluation report

> {report['honest_note']}

| Metric | Measured value |
|---|---|
| Dataset | {d['total_tickets']} synthetic tickets (train {d['train']} / test {d['test']}) |
| Knowledge base | {d['kb_articles']} articles |
| Category accuracy (held-out) | {report['category_accuracy']*100:.1f}% |
| Category macro-F1 | {report['category_macro_f1']:.3f} |
| Urgency-band accuracy | {report['urgency_band_accuracy']*100:.1f}% |
| Retrieval Recall@3 | {report['retrieval_recall_at_3']*100:.1f}% on {report['retrieval_queries']} labelled queries |
| Latency | {report['latency_ms_per_ticket_mean']} ms/ticket mean, {report['latency_ms_per_ticket_median']} ms median |
| Human-review rate | {report['human_review_rate']*100:.1f}% of test tickets |

## Failure cases ({len(report['failure_cases'])})

"""
    if report["failure_cases"]:
        for f in report["failure_cases"]:
            md += (f"- \"{f['subject']}\" — true {f['true_category']}/{f['true_urgency']}, "
                   f"predicted {f['predicted_category']}/{f['predicted_urgency']} "
                   f"(confidence {f['confidence']})\n")
    else:
        md += "None on this synthetic held-out split. That reflects template-generated data, " \
              "not a claim about real support traffic — see README limitations.\n"
    (OUT / "eval_report.md").write_text(md, encoding="utf-8")

    print(f"dataset        {d['total_tickets']} synthetic tickets (train {d['train']} / test {d['test']})"
          f" · {d['kb_articles']} KB articles")
    print(f"category       accuracy {report['category_accuracy']*100:.1f}% · macro-F1 {report['category_macro_f1']:.3f}")
    print(f"urgency band   accuracy {report['urgency_band_accuracy']*100:.1f}%")
    print(f"retrieval      Recall@3 {report['retrieval_recall_at_3']*100:.1f}%")
    print(f"latency        {report['latency_ms_per_ticket_mean']} ms/ticket mean")
    print(f"human review   {report['human_review_rate']*100:.1f}% flagged")
    print(f"outputs        {OUT}")


if __name__ == "__main__":
    main()
