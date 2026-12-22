# TicketTriage AI — research & uniqueness note

Per the research-uniqueness protocol: evidence first, no "nobody can build
this" claims. Allowed claim: *no existing lightweight tool found combining
from-scratch inspectable triage + citation-grounded extractive drafts +
human-review guardrails + full-stack UI/API at zero cost; demand shown by the
enterprise market below; measured proof in `outputs/eval_report.md`.*

## Demand

- AI customer-support automation is one of the most consistently hired
  applied-AI niches: support-ops, CX-automation and "AI agent" roles routinely
  name ticket classification, intent detection, RAG over help centres,
  sentiment/urgency routing and human-in-the-loop review.
- Every SaaS/e-commerce team has the pain: manual ticket sorting, slow first
  response, inconsistent answers. First-response time and deflection rate are
  board-level support metrics, so triage quality is directly monetisable.
- The exact skill intersection this proves — NLP classification + retrieval
  (RAG) + full-stack product (API + UI) + evaluation discipline — matches
  full-stack AI engineer job descriptions far better than a notebook demo.

## Competitors / gap

| Tool | What it does well | Gap this project targets |
|---|---|---|
| Zendesk AI | Mature intent/sentiment/language detection, auto-triage inside Zendesk | Per-agent add-on pricing, locked to Zendesk, black-box models, overkill for small teams |
| Intercom Fin | Strong LLM answers from help centre, good UX | Per-resolution pricing, Intercom lock-in, generated text can drift from policy, data leaves your infra |
| Freshdesk Freddy | Auto-triage, canned-response suggestions in Freshdesk | Suite lock-in, opaque scoring, limited auditability of why a ticket routed where |
| Generic LLM chatbots | Fluent replies | No category/urgency/SLA routing, no citations guarantee, hallucination + API cost, no eval harness |
| **TicketTriage AI** | Transparent NB + TF-IDF, citation-grounded extractive draft, SLA routing, human-review flag, self-hosted, $0, no keys | Synthetic data, extractive (not fluent) drafts, stdlib server — stated plainly |

The gap is not "better AI than Zendesk" — it is **auditable, self-hostable,
zero-cost triage for small teams** who cannot justify enterprise CX suites,
plus a codebase a hiring manager can read end to end in minutes.

## Uniqueness scorecard (ship ≥ 70)

| Criterion | Score | Justification |
|---|---|---|
| Demand evidence /25 | 21 | Enterprise market (Zendesk/Intercom/Freshdesk AI) proves willingness to pay; hiring keywords match directly. Docked: no first-hand client/job-post count attached. |
| Gap vs existing tools /25 | 18 | Cost/lock-in/auditability gap for small teams is real and named; but incumbents are far more capable overall. |
| Real integration depth /20 | 17 | Working full-stack app: API + UI + queue board + stats, live-server test, curl-verified. Docked: stdlib server, no auth/persistence. |
| Measured proof /20 | 16 | Held-out eval (accuracy, macro-F1, urgency, Recall@3, latency, review rate), confusion matrix, failure list, 48 tests. Docked: synthetic data caps external validity. |
| Ahmad-edge fit /10 | 9 | Full-stack + RAG + NLP + evaluation discipline is exactly his scarce combination. |
| **Total** | **81/100** | Ships (≥70); below flagship bar (85) honestly because of synthetic data + stdlib stack. |

## Reviewer attacks, answered

1. **"100% accuracy is fake."** It is real on held-out *synthetic* tickets and
   labelled as such everywhere; templates are clean, so the number proves
   pipeline correctness, not real-world accuracy. Urgency (90.0%) and the
   failure list show where it actually breaks.
2. **"Naive Bayes / TF-IDF is old tech."** Deliberately: inspectable, zero
   dependencies, ~0.2 ms/ticket, no keys. Roadmap adds embeddings + LLM
   rewriting with citation checks; the eval harness makes that comparison
   measurable instead of vibes.
3. **"Extractive draft isn't AI generation."** Correct, and claimed as a
   feature: every sentence traces to a cited KB article, so it cannot invent
   refund policy. Fluency is traded for auditability, openly.
4. **"Stdlib http.server isn't full-stack."** It is a real client/server app
   (UI, JSON API, state, queue board) with an honestly disclosed stack and a
   framework-shaped contract ready for FastAPI + React. Nothing is faked.
5. **"47.5% human-review rate is high."** By design: urgent + low-confidence
   tickets are exactly the ones a human should see. The rate is a tunable
   safety dial, reported rather than hidden.
6. **"Where's the real data?"** Synthetic by necessity (no customer data
   available); `data.py` is the documented seam for real labelled tickets, and
   no metric is presented as production performance.
