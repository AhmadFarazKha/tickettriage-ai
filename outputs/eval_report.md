# TicketTriage AI — evaluation report

> Synthetic template-generated tickets; metrics measure the pipeline on held-out synthetic data, not real customer traffic.

| Metric | Measured value |
|---|---|
| Dataset | 160 synthetic tickets (train 120 / test 40) |
| Knowledge base | 20 articles |
| Category accuracy (held-out) | 100.0% |
| Category macro-F1 | 1.000 |
| Urgency-band accuracy | 90.0% |
| Retrieval Recall@3 | 100.0% on 20 labelled queries |
| Latency | 0.221 ms/ticket mean, 0.209 ms median |
| Human-review rate | 47.5% of test tickets |

## Failure cases (4)

- "Change delivery address for order ORD-7735" — true shipping/high, predicted shipping/critical (confidence 1.0)
- "Suggestion to improve search" — true general/medium, predicted general/low (confidence 1.0)
- "Suggestion to improve search" — true general/medium, predicted general/low (confidence 1.0)
- "Privacy and data export question" — true general/high, predicted general/medium (confidence 1.0)
