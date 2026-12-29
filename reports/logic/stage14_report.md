# MathRank Logic — Stage 14 decision

**Decision: pause neural training and strengthen the benchmark/symbolic baseline.** The new question is whether a candidate score combining implication probability and predicted verification cost increases the number of confirmed implications within a fixed time. The ratio in [the research framing](../../research/logic/cost_aware_retrieval.md) remains a hypothesis. Stage 14 trained no neural network and did not open the new sealed test.

## Evidence produced

The [source audit](real_data_report.md) curated 650 explicitly file-licensed SMT-LIB QF_LIA formulas across 18 source-origin families: 204 train, 335 dev and 111 sealed test. QF_LRA was inspected, but the fixed compact/licensed/tractable selection yielded no eligible formula, so all scored results are **QF_LIA-only**. The sealed test has only IDs and hashes; no test qrels exist. On dev, 100 queries × 200 non-self documents give **20,000 complete checks**, with 170 proven implications, 19,830 counterexamples and zero UNKNOWN. Only **42** queries have a positive non-self document and enter Verified Recall. CircularTrains contributes 138 of 170 positives, a substantial concentration.

| Method | Verified Recall @10 SMT calls | Verified Recall @10 ms | P95 actual latency at 10 ms | Index/model build | Observed process RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.022 | 0.020 | 12.94 ms | 0 s | 238 MB |
| BM25 | 0.407 | 0.386 | 10.74 ms | 0.019 s | 241 MB |
| Frozen E5 | 0.308 | 0.000 | 129.96 ms | 25.83 s | 1,795 MB |
| AST Similarity | 0.347 | 0.361 | 10.70 ms | 7.52 s | 245 MB |
| Symbolic Index | 0.633 | 0.632 | 10.90 ms | 7.52 s | 249 MB |
| Full SMT | 0.062 | 0.003 | 11.38 ms | 0 s | 252 MB |
| Oracle Ranking† | 0.989 | 0.973 | 10.89 ms | privileged | 256 MB |
| BM25/cost heuristic | 0.592 | 0.492 | 11.03 ms | 7.54 s | 260 MB |

† Oracle has access to complete relevance and measured pair cost; its ranking computation is not deployable and its latency excludes obtaining that privileged information. Its row is an upper-bound diagnostic, not a practical method. The cost heuristic uses a **fixed structural proxy**, not fitted probabilities or solver-time estimates. The reported 10 ms P95 can exceed 10 ms because an in-flight check is charged and its late result discarded. Frozen E5's ranking alone misses this deadline. At **25 ms**, BM25 reaches **0.945** and the symbolic index and cost heuristic each reach **0.952**. All three reach 1.0 at **50 ms**. Full SMT reaches 1.0 only after all 200 checks, at P95 about **411 ms** in this run. The SAT counterexample model is extracted and replayed; that step adds **8.33 s** across the 20,000 pair labels. Common corpus parsing costs about **0.65 s** on cold start and is included in cold P95, alongside the build figures above.

The [symbolic report](symbolic_index_report.md) documents normalization, postings, inclusion, bound checks, incremental SMT and cache. It soundly proves only **2/170** observed positives without a solver, with zero false proofs. Thus its 10-call gain comes from ordering, not a comprehensive implication index. A family-cluster bootstrap for the 10-call symbolic-versus-BM25 gap spans about **−0.001 to 0.648** with five dev families. At 10 ms, the cost heuristic gains **0.106** over BM25 and the symbolic index gains **0.246**, but family-cluster intervals include zero for both comparisons. The [cost report](verification_cost_report.md) finds a solver P95/P5 ratio of 22.3, but most checks are cheap in absolute terms. BM25 score and AST size correlate with cost, without demonstrating a calibrated prediction model. The [full scaling CSV](scaling_results.csv), [per-query CSV](scaling_per_query.csv), [complete pair table](dev_pair_results.csv) and [notebook](../../notebooks/10_real_logic_benchmark.ipynb) expose both budget types and all query results.

## Research gate

1. **Uneliminated gap to a strong symbolic method:** not established. Oracle headroom exists at 10 calls, but the present index is incomplete for disjunctive QF_LIA; a stronger Boolean-aware or faithful GreenTrie-style implementation could close it.
2. **Heterogeneous cost:** yes in relative terms, with 0.099–2.200 ms between solver P5 and P95, plus material model-replay cost, but all evaluated relations come from a narrow, fast QF_LIA subset.
3. **Gain exceeding ML overhead:** not established. The fixed cost proxy's apparent 10 ms gain is source-concentrated, only 0.007 by 25 ms and needs a 7.54 s build; frozen E5 is too slow for the 10–25 ms operating points. No new ML method was trained.

The responsible next step is to diversify beyond one source generator, obtain tractable QF_LRA and longer-cost cases, improve the symbolic baseline, repeat timing on multiple runs/hardware, and then use the sealed test once for a prespecified comparison. If a robust gap still does not appear, close or reframe learned cost-aware retrieval. Nothing here changes MathRank v1.0.1, the Stage 13 pilot, or the official MathNet-Retrieve evaluation.

## Reproduction and validation

From the repository root, install `pip install -e ".[logic-real,dense,test,lint]"`; run `python scripts/download_logic_real.py`, `python scripts/audit_logic_archives.py`, `python scripts/prepare_logic_real.py`, then `python scripts/run_logic_real.py` with the pinned local E5 snapshot. Without E5, use `--skip-e5` and mark its row unavailable. Run `python scripts/build_logic_real_notebook.py` to regenerate the notebook, then execute it from the repository root. The input archives, formula Parquet and E5 weights remain outside Git; SHA-256 manifests and config specify their identity. Stage 14 code uses the existing frozen E5 revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` and Z3 4.16.0.0. The final validation passed **127 pytest cases**, Ruff lint and formatting across **207 files**, and sequential notebook execution of **5 code cells**. Pytest emitted one pre-existing FastAPI/Starlette deprecation warning; notebook execution emitted a Windows ZMQ event-loop warning without failing.
