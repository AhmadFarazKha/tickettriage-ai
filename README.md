# TicketTriage AI — Full-Stack Support Ticket Triage

A complete, runnable full-stack AI product that triages customer-support
tickets end to end: **category classification, urgency scoring, sentiment,
SLA target + queue routing, knowledge-base retrieval, and a citation-grounded
draft reply** — with a human-review flag whenever confidence is low or the
ticket is urgent. Built by **Ahmad Faraz Khan** (Islamabad, Pakistan · open to
remote worldwide).

![Real run output](outputs/cli_output.png)

## Why this exists

Small support teams drown in manual sorting: every ticket must be read,
categorised, prioritised, routed and answered from the help centre. Enterprise
suites (Zendesk AI, Intercom Fin, Freshdesk Freddy) solve this, but with
per-seat pricing, vendor lock-in and black-box behaviour. TicketTriage AI is
the transparent, self-hostable core of that workflow: every score is
inspectable, every draft cites the exact KB article it came from, and nothing
is auto-sent when the system is unsure. See [RESEARCH.md](RESEARCH.md) for the
demand/gap analysis and scorecard.

## Features

- **Category classifier** — multinomial Naive Bayes implemented from scratch
  (tokenizer, light stemming, Laplace smoothing, calibrated-ish posteriors)
  over billing / technical / account / shipping / general.
- **Urgency engine** — transparent lexicon + signal scoring (outage, refund,
  deadline, VIP, escalation, "no rush" dampers) → low/medium/high/critical.
- **Sentiment** — lexicon score with positive/negative/neutral label.
- **SLA + routing** — first-response target per band (15 min → 1 business day)
  and queue names (`billing-priority`, `on-call-escalations`, …).
- **Retrieval-grounded replies (RAG-style)** — TF-IDF cosine retrieval
  implemented from scratch over a bundled 20-article knowledge base; the
  draft reply is assembled extractively from the top article with `[KB-xx]`
  citations. No hallucinated policy text, no external API keys.
- **Human-in-the-loop guardrail** — low confidence (<0.60), weak retrieval or
  high/critical urgency sets `human_review_required` and banners the draft.
- **Real full-stack app** — JSON API + single-page UI (form, results panel,
  live queue board, stats) served by one process.

### Honest stack note

FastAPI/Flask were not available in the build environment, so the backend is
Python **standard-library `http.server`** with a vanilla-JS frontend — stated
plainly rather than dressed up. The API contract is framework-shaped on
purpose (`POST /api/triage`, `GET /api/health`, `GET /api/stats`) so it moves
to FastAPI + React without changing clients; that migration is the first
roadmap item. The NLP core has **zero runtime dependencies** (Pillow only
regenerates the demo charts).

## Architecture

```mermaid
flowchart LR
    UI[Single-page UI<br/>vanilla JS] -->|POST /api/triage| API[stdlib http.server<br/>JSON API]
    API --> ENG[TriageEngine]
    ENG --> NB[Naive Bayes<br/>category + confidence]
    ENG --> URG[Urgency lexicon<br/>+ sentiment]
    ENG --> RET[TF-IDF retriever<br/>20-article KB]
    NB --> ROUTE[SLA + queue routing]
    URG --> ROUTE
    RET --> DRAFT[Extractive draft<br/>with KB citations]
    ROUTE --> OUT[JSON result +<br/>human-review flag]
    DRAFT --> OUT
    OUT --> UI
```

## Measured results (real, reproducible)

Held-out evaluation on a **synthetic, template-generated** labelled dataset —
run `python scripts/run_demo.py` to reproduce (`outputs/eval_report.md`):

| Metric | Measured |
|---|---|
| Dataset | 160 synthetic tickets (train 120 / test 40), 20 KB articles |
| Category accuracy (held-out) | **100.0%** |
| Category macro-F1 | **1.000** |
| Urgency-band accuracy | **90.0%** |
| Retrieval Recall@3 | **100.0%** on 20 labelled paraphrase queries |
| Latency | **≈0.2 ms/ticket** mean |
| Human-review rate | **47.5%** of test tickets flagged |
| Tests | **48 unittest tests, all passing** (incl. live-server test) |

⚠️ The 100% category score reflects clean synthetic templates, **not** real
support traffic — it proves the pipeline learns and generalises across held-out
phrasings, nothing more. Urgency failures (4/40) are listed honestly in
`outputs/eval_report.md`.

![Confusion matrix](outputs/confusion_matrix.png)
![Categories and urgency](outputs/category_urgency_chart.png)

## Quick start

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/tickettriage-ai
cd tickettriage-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # Pillow only, for demo charts
python scripts/serve.py --port 8000    # open http://127.0.0.1:8000/
python scripts/run_demo.py             # regenerate eval + charts in outputs/
python -m unittest discover -s tests   # 48 tests
```

### Windows PowerShell

```powershell
git clone https://github.com/AhmadFarazKha/tickettriage-ai
cd tickettriage-ai
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\serve.py --port 8000
python scripts\run_demo.py
python -m unittest discover -s tests
```

## API usage

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/stats
curl -X POST http://127.0.0.1:8000/api/triage \
  -H "Content-Type: application/json" \
  -d '{"subject":"Charged twice for invoice INV-2041",
       "body":"I was charged twice on my card and need a refund of the duplicate payment urgently."}'
```

Response (abridged): `category`, `confidence`, `category_probabilities`,
`urgency_score/band/signals`, `sentiment`, `sla_first_response`, `queue`,
`retrieved_kb` (top-3 with scores), `citations`, `draft_reply`,
`human_review_required`, `latency_ms`. Invalid payloads return 400/413 with a
JSON `error`. Sample outputs: `outputs/sample_triage_outputs.json`,
`examples/sample_tickets.json`.

## Project layout

```
tickettriage/   data.py (synthetic tickets + KB) · nlp.py (NB + TF-IDF from scratch)
                engine.py (urgency/SLA/draft) · server.py (API + UI) · evaluate.py · charts.py
                static/index.html (single-page frontend)
scripts/        serve.py · run_demo.py
tests/          48 unittest tests incl. live HTTP server test
outputs/        eval_report.json/.md · charts · sample triage outputs
examples/       sample tickets to paste into the UI
```

## Limitations (honest)

- **Synthetic data**: tickets are template-generated and labelled as such;
  real traffic is messier and accuracy will be lower. The dataset module is
  the seam where real labelled tickets drop in.
- **Extractive draft, not an LLM**: the reply quotes the top KB article with
  citations — safe and auditable, but less fluent than a generated reply.
- **Stdlib server**: single-process `http.server`, in-memory stats, no auth,
  no persistence, no multi-tenancy. Fine for a demo/internal tool, not SaaS.
- **English lexicon** for urgency/sentiment; no Urdu/multilingual handling yet.
- Naive Bayes assumes word independence; TF-IDF has no semantic matching.

## Roadmap

1. FastAPI backend + React frontend (same API contract), Postgres persistence,
   auth and per-team queues.
2. Embedding retrieval (sentence-transformers / pgvector) beside TF-IDF with
   hybrid ranking and Recall@k comparison.
3. Optional LLM draft rewriting **constrained to retrieved citations**, with
   citation-coverage checks before send.
4. Train on real anonymised tickets; active-learning loop from human-review
   corrections; drift + confidence calibration reports.
5. Urdu/Roman-Urdu ticket support; webhook intake (email/WhatsApp) and
   Zendesk/Freshdesk importers.

## Credits & license

Built by Ahmad Faraz Khan. All code, KB articles and synthetic data are
original to this project; no external datasets, models or API keys. Charts
rendered with Pillow. MIT License — see [LICENSE](LICENSE).

**Author:** Ahmad Faraz Khan — Senior Full-Stack AI Engineer, Islamabad,
Pakistan. Open to AI / ML / full-stack roles, remote worldwide and
Islamabad/Rawalpindi. GitHub: https://github.com/AhmadFarazKha
