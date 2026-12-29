# Stage 15: verification cost and prediction gate

## Measured QF_LIA development costs

The fully labelled native dev pool contains **111,890** directed non-self checks, with zero UNKNOWN. The same Z3 4.16.0.0 incremental verifier was used per query; every SAT counterexample was replayed. Timings are local measurements, not hardware-independent complexity labels. Source archive, pool digest and pair timeout are pinned in [`configs/logic_multisource.yaml`](../../configs/logic_multisource.yaml) and [`data/logic_multisource/native_qrels_manifest.json`](../../data/logic_multisource/native_qrels_manifest.json).

| Outcome | P5 solve | Median solve | P95 solve | Median conversion + solve + replay | P95 total |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAT, non-implication (111,525) | 0.184 ms | 0.615 ms | 2.129 ms | 1.069 ms | 2.933 ms |
| UNSAT, implication (365) | 0.035 ms | 0.110 ms | 0.211 ms | 0.228 ms | 0.381 ms |

Across all pairs, solve P5/median/P95/P99 are **0.177/0.614/2.128/3.234 ms**. The all-pair P95/P5 ratio is about **12.0**, but positive checks in this pool are usually very cheap. A useful cost model would need to distinguish harder, still-relevant candidates across multiple generators; these data do not establish that opportunity. Most pairs are SAT negatives (99.67%), so a cost summary dominated by them should not be mistaken for the expected cost of verifying a positive result.

The Spearman association between `(query AST size + document AST size)` and solve time is **0.572** over all pairs. Within SMPT origin families it ranges from **0.552 to 0.796**. Similar associations for combined variable and constraint counts are **0.555** and **0.561**. These are descriptive associations, not calibrated predictions of `T`, and family/solver-state effects can confound them. A learned time predictor has **not** been fitted, because no independent second generator has native positive relations for source-held-out validation. Timeout/UNKNOWN must remain censored rather than being encoded as a negative or as a fixed cheap cost.

## Consequence for the budget-aware score

The proposed quantity `pτ = P(Y=1, T≤τ | q,d)` and the score `p̂τ / (Ê[min(T,τ)] + ε)` are defined in the [research protocol](../../research/logic/budget_aware_learning.md). Stage 15 has **no estimate of either term**. The fixed BM25/AST cost proxy is a baseline heuristic and is labelled accordingly in the [ranking table](ranking_results.csv); it is not represented as a probability or a learned expected runtime. The five wall-clock budgets include request-time feature extraction, ranking, incremental solver work and any late first check. Index build is reported separately for cold-start accounting.

The practical decision is to collect a source-diverse labelled pool before fitting CatBoostRegressor or claiming a budget-aware learning gain. With 5–20 ms budgets, even a few milliseconds of feature or model inference can erase savings from reordering sub-millisecond positive checks.
