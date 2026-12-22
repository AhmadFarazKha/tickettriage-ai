"""PIL charts rendered from real evaluation numbers (no fake screenshots)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG, INK, MUTED, ACCENT, ACCENT2 = (15, 23, 42), (241, 245, 249), (148, 163, 184), (37, 99, 235), (14, 165, 233)
BAND_COLORS = {"low": (22, 163, 74), "medium": (217, 119, 6), "high": (234, 88, 12), "critical": (220, 38, 38)}


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _canvas(title: str, subtitle: str, w: int = 1280, h: int = 720):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 10], fill=ACCENT2)
    d.text((56, 42), title, font=_font(40), fill=INK)
    d.text((56, 98), subtitle, font=_font(22), fill=MUTED)
    return img, d


def confusion_chart(report: dict, out: Path) -> Path:
    classes = report["dataset"]["categories"]
    matrix = report["confusion_matrix"]
    img, d = _canvas("TicketTriage AI — confusion matrix",
                     f"Held-out synthetic test set · n={report['dataset']['test']} · "
                     f"accuracy {report['category_accuracy']*100:.1f}% · macro-F1 {report['category_macro_f1']:.3f}")
    cell, x0, y0 = 92, 310, 185
    peak = max(max(row.values()) for row in matrix.values()) or 1
    for j, pred in enumerate(classes):
        d.text((x0 + j * cell + 8, y0 - 34), pred[:9], font=_font(19), fill=MUTED)
    d.text((x0, y0 - 72), "predicted →", font=_font(19), fill=ACCENT2)
    for i, true in enumerate(classes):
        d.text((70, y0 + i * cell + 38), true, font=_font(21), fill=INK)
        for j, pred in enumerate(classes):
            value = matrix[true][pred]
            intensity = value / peak
            color = (int(20 + 30 * intensity), int(40 + 90 * intensity), int(80 + 155 * intensity)) \
                if i == j else (int(60 + 120 * intensity), 45, 55)
            x, y = x0 + j * cell, y0 + i * cell
            d.rounded_rectangle([x + 3, y + 3, x + cell - 3, y + cell - 3], 12, fill=color)
            d.text((x + cell // 2 - 10, y + cell // 2 - 16), str(value), font=_font(30), fill=INK)
    d.text((56, 720 - 40), "Rows = true category · diagonal = correct · synthetic data, honestly labelled",
           font=_font(19), fill=MUTED)
    img.save(out)
    return out


def category_urgency_chart(report: dict, out: Path) -> Path:
    img, d = _canvas("TicketTriage AI — categories & urgency",
                     f"Recall@3 {report['retrieval_recall_at_3']*100:.1f}% · urgency-band accuracy "
                     f"{report['urgency_band_accuracy']*100:.1f}% · {report['latency_ms_per_ticket_mean']} ms/ticket")
    cats = report["dataset"]["categories"]
    counts = report["category_test_counts"]
    peak = max(counts.values()) or 1
    d.text((56, 160), "Test tickets per category", font=_font(24), fill=INK)
    for i, cat in enumerate(cats):
        y = 210 + i * 78
        d.text((56, y + 6), cat, font=_font(21), fill=MUTED)
        width = int(430 * counts.get(cat, 0) / peak)
        d.rounded_rectangle([220, y, 220 + width, y + 38], 9, fill=ACCENT)
        d.text((232 + width, y + 6), str(counts.get(cat, 0)), font=_font(21), fill=INK)
    d.text((740, 160), "Predicted urgency bands", font=_font(24), fill=INK)
    pred = report["urgency_pred_counts"]
    peak_u = max(pred.values()) if pred else 1
    for i, band in enumerate(("low", "medium", "high", "critical")):
        y = 210 + i * 78
        d.text((740, y + 6), band, font=_font(21), fill=MUTED)
        width = int(330 * pred.get(band, 0) / peak_u)
        d.rounded_rectangle([880, y, 880 + max(width, 4), y + 38], 9, fill=BAND_COLORS[band])
        d.text((892 + width, y + 6), str(pred.get(band, 0)), font=_font(21), fill=INK)
    d.text((56, 640), f"Human-review rate {report['human_review_rate']*100:.1f}% — low-confidence and urgent "
                      "tickets are flagged, never auto-sent.", font=_font(20), fill=MUTED)
    img.save(out)
    return out


def cli_output_chart(report: dict, sample: dict, out: Path) -> Path:
    img, d = _canvas("TicketTriage AI — real run output",
                     "Rendered from the actual evaluation + one live triage call", h=760)
    lines = [
        f"$ python scripts/run_demo.py",
        f"dataset        {report['dataset']['total_tickets']} synthetic tickets "
        f"(train {report['dataset']['train']} / test {report['dataset']['test']}) · {report['dataset']['kb_articles']} KB articles",
        f"category       accuracy {report['category_accuracy']*100:.1f}% · macro-F1 {report['category_macro_f1']:.3f}",
        f"urgency band   accuracy {report['urgency_band_accuracy']*100:.1f}%",
        f"retrieval      Recall@3 {report['retrieval_recall_at_3']*100:.1f}% on {report['retrieval_queries']} labelled queries",
        f"latency        {report['latency_ms_per_ticket_mean']} ms/ticket mean",
        f"human review   {report['human_review_rate']*100:.1f}% of test tickets flagged",
        "",
        f"$ POST /api/triage  \"{sample['subject']}\"",
        f"-> category={sample['category']} ({sample['confidence']*100:.1f}%)  urgency={sample['urgency_band']} "
        f"({sample['urgency_score']}/100)  sentiment={sample['sentiment']}",
        f"-> queue={sample['queue']}  SLA={sample['sla_first_response']}  citations={', '.join(sample['citations'])}",
        f"-> human_review_required={sample['human_review_required']}",
    ]
    y = 180
    for line in lines:
        d.text((56, y), line, font=_font(22), fill=(134, 239, 172) if line.startswith("$") else INK)
        y += 42
    img.save(out)
    return out
