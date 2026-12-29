# Stage 15: budgeted ranking on fully labelled native dev

## Decision

**Do not train or claim a budget-aware learning gain.** The current native-positive pool comes from one generator only. In the fixed 335-document SMPT dev corpus, plain BM25 is the best *operational* method at the measured 5–100 ms budgets after charging query feature preparation. In the balanced-order run its Verified Recall is **0.793 at 20 ms**, **0.986 at 50 ms** and **1.000 at 100 ms**. The 20 ms Oracle value of 1.000 is privileged and excludes the cost of obtaining its ordering; its 0.207 gap over BM25 is a diagnostic ceiling before model inference overhead. A separate sequential-order run shows substantial millisecond timing variation, so these exact short-budget scores are not stable deployment estimates.

## Protocol

All 140 queries with at least one source-native positive use the same 335-document pool. The [complete 111,890-pair qrels](../../data/logic_multisource/native_qrels.parquet) have 365 UNSAT implications, 111,525 SAT counterexamples and zero UNKNOWN. All formulas are QF_LIA. No sealed test was opened. Source-model variable namespaces are separated for solver checks; raw source text is used for BM25, whereas symbolic checks use the typed namespace needed for sound implication claims. This gives the symbolic methods source-group information through variable identity that BM25 does not receive, limiting a direct method comparison. Query time starts before text tokenization or fresh symbolic parsing, includes query features and rank computation, then uses live incremental Z3 checks until the 100 ms maximum budget. Method order rotates for each successive query to reduce time-of-run bias. A check finishing after a budget is charged to latency but its result is not credited. Macro Verified Recall gives each of the 140 positive queries equal weight. P95 latency is actual wall time for the attempted work, so it may exceed the deadline. Build time is separate cold-start cost.

The legacy symbolic index is built afresh from the **Stage 14 code** but tested on the new, larger, explicitly namespaced Stage 15 pool. Its numbers below are **not a revision of Stage 14's published results**. The strong index adds bounded DNF branches, canonical linear bounds, an exact-atom subset trie, inverted postings and cached proofs. It is GreenTrie-inspired only; it is not GreenTrie. Neither index uses qrels, SMT outcomes or measured pair costs for operational ranking. The source-model namespace is required for the chosen logical semantics, but it does encode grouping in symbolic comparisons; a later benchmark should supply explicit variable mappings to all methods.

## Actual development results

| Method | Verified Recall @5 ms | @10 ms | @20 ms | @50 ms | @100 ms | P95 latency @20 ms | Index build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.060 | 0.292 | **0.793** | **0.986** | **1.000** | 21.28 ms | 0.035 s |
| BM25 + fixed AST cost proxy | 0.000 | 0.141 | 0.731 | 0.979 | 1.000 | 20.83 ms | 1.217 s |
| Stage 14 symbolic code on Stage 15 pool | 0.000 | 0.000 | 0.000 | 0.849 | 0.964 | 54.35 ms | 12.207 s |
| Strong symbolic | 0.000 | 0.000 | 0.000 | 0.392 | 0.953 | 84.01 ms | 64.736 s |
| Oracle diagnostic† | 0.980 | 1.000 | 1.000 | 1.000 | 1.000 | 21.00 ms† | privileged |
| CatBoostRanker | — | — | — | — | — | — | not trained: diversity gate |
| Budget-Aware Ranker | — | — | — | — | — | — | not trained: diversity gate |

† The Oracle consumes the full qrels and measured pair costs to order candidates. Its reported latency begins **after that impossible-to-obtain ordering is supplied**; it is an optimistic diagnostic, not a deployable method or a fair latency competitor. The full machine-readable [ranking results](ranking_results.csv) include P50/P95, accepted/attempted calls, build time, status and shared-process RSS. The process RSS contains **all concurrently loaded indices**, so it is an upper bound for this experiment, not an isolated per-method memory footprint.

The cost proxy computes only the AST node count it needs; its query extraction and approximately **1.18 s** document feature build are charged. This demonstrates why solver-call savings alone are insufficient evidence of end-to-end speedup. At 20 ms, the legacy symbolic index's P95 query setup is **54.35 ms**; strong symbolic setup is **84.01 ms**. Five NeighborGrid queries (e.g. `ee35726a211652b00950`, `RC-15.smt2`) require about **197–228 ms** for the strong method's setup and verify nothing within 100 ms. A profile of this example separated fresh parsing, variable namespacing and structural compilation into roughly 9, 22 and 156 ms on a less busy run. The evaluated queries are also members of the indexed corpus: the timer charges fresh parse/linear compilation, while DNF query branches are reused from the index. A truly novel symbolic query may need additional compilation. A cache-hit benchmark could be faster, but it was not substituted for the fresh-query estimate.

## Symbolic ablation and soundness

| Variant | Sound proofs among evaluated pairs | False proofs | Verified Recall @50 ms | Build |
| --- | ---: | ---: | ---: | ---: |
| Stage 14 symbolic code | 14 | 0 | 0.849 | 12.207 s |
| Strong symbolic | 22 | 0 | 0.392 | 64.736 s |
| Without bounded DNF | 15 | 0 | 0.398 | 27.519 s |
| Without normalized bounds | 20 | 0 | 0.402 | 49.164 s |
| Without exact-atom trie | 22 | 0 | 0.396 | 48.983 s |

The new linear canonicalizer handles Z3 integer numerals that the Stage 14 `_constant` helper did not recognize. This raises sound direct proofs, but **22/365 positive pairs is still a small fraction**. DNF expansion accounts for seven additional proofs versus its ablation; normalized bounds account for two. The trie is a ranking accelerator/heuristic here, not an additional proof rule. The 50 ms ablation differences are small relative to setup-time variation; none supports a quality claim. Build time for DNF is material. The [ablation CSV](ablation_results.csv) and [proof manifest](../../data/logic_multisource/ranking_manifest.json) provide all budgets and counts.

The fixed-seed, paired **origin-family** bootstrap in [paired_intervals.csv](paired_intervals.csv) gives a Strong-minus-BM25 Verified Recall difference of **−0.793 [−0.879, −0.650] at 20 ms** and **−0.593 [−0.982, −0.308] at 50 ms**. There are only five origin-family clusters, all from SMPT. These intervals describe this run and cannot capture run-to-run latency variation or cross-generator generalization. No multiple stochastic training seeds are applicable because no stochastic model was fitted.

## Reproduction and limits

Run `python scripts/prepare_logic_multisource.py`, `python scripts/probe_logic_sources.py`, `python scripts/label_logic_multisource.py`, `python scripts/run_logic_multisource.py`, then `python scripts/build_logic_multisource_notebook.py` from the repository root with the pinned archives from Stage 14. The label script checks pool completeness, counterexample flags and checksums; the ranking script checks both test seals and qrels integrity, then cross-checks each live solver result against the complete labels. The [notebook](../../notebooks/11_budget_aware_ranking.ipynb) reads only dev data and renders the [figures](figures/stage15_ranking_curves.png). A [sequential-order timing diagnostic](sequential_timing_diagnostic.csv) on the same pool gave BM25 **0.555** and Strong symbolic **0.000** at 20 ms; at 50 ms they were **0.986** and **0.067**. The balanced-order run above gave **0.793/0.000** and **0.986/0.392**. Thus BM25's direction of advantage is consistent, while exact symbolic recall at 50 ms is sensitive to workstation load and evaluation order. Orders, pool membership and labels are deterministic; latency is not byte-for-byte reproducible. No claim beyond this one-generator QF_LIA dev pool is warranted. A second independent generator with native positive pairs and full labels is needed before training, calibration, source-held-out evaluation or opening either sealed test.
