# MathRank Logic — Stage 13 feasibility report

**Verdict: change the research framing before training.** Directed implication retrieval over typed linear constraints is feasible to label with SMT. The present synthetic corpus does not demonstrate a need for a learned box model, and the geometric/solver combination is not novel on its own. Preserve MathRank v1.0.1 and its production service; this work lives on `research/mathrank-logic`.

## Scope and evidence

The formal relation is (S(A)\subseteq S(B)\) for a shared explicit integer or real domain. `src/logic/` implements a bounded AST parser without `eval`, typed Z3 conversion, two directed implication checks, five-way relation classification, counterexample replay, timeouts, in-process cache and status-only logging. Contradictions and tautologies are detected separately; the generated main corpus contains neither. The input grammar covers a limited integer-coefficient affine subset of QF_LIA/QF_LRA and is not a general SMT-LIB/LaTeX parser.

The [dataset report](dataset_report.md) and [manifest](../../data/logic/manifest.json) record 300 generated formulas, 25 independent source families, 3,300 ordered non-self pairs and 684 complete same-domain retrieval qrels on a 36-document test corpus. Train/dev/test/OOD contain 180/48/36/36 formulas. Retrieval metrics use 33 queries with at least one non-self forward positive. Four relation counts are 160 equivalent, 1,034 forward, 1,034 reverse and 1,072 incomparable. No generated label is UNKNOWN. A second solver, cvc5 1.5.0, agreed with Z3 on 80 directed checks from 40 stratified pairs. The [exhaustive leakage audit](leakage_audit.json) found **0 positive cross-split implications among 26,208 directed same-domain comparisons**; its formula checksum matches the final manifest. None of these formulas is a licensed external SMT-LIB example.

## Measured baselines

All methods used the same 36-document corpus and 33 queries, excluding self-ID. Forward relevance includes EQUIVALENT and FORWARD. Equivalent relevance is reported separately. Times are local single-query observations from one Windows run; E5 used a pinned local `intfloat/multilingual-e5-small` snapshot on Intel Arc A380 and an existing embedding cache. `P50/P95` include query handling; `build` includes model load/index construction. RSS is sampled process peak, with libraries retained across methods, so memory rows are not isolated-process footprints. [Full CSV](baseline_results.csv), [per-query data](per_query.csv) and the [results manifest](results_manifest.json) contain unrounded values, every budget and precision metric, and checksums. **This pilot test was visible during implementation; these descriptive comparisons are not a sealed confirmatory test of H1–H4.**

| Method | Forward R@5 | Forward R@10 | MRR@10 | Equiv. R@10 | Verified R@10 | SMT calls | P50/P95 ms | Build ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | .253 | .364 | .301 | .192 | .364 | 0 | .013/.017 | .001 | 440 |
| BM25 | .543 | **.917** | .719 | 1.000 | **.917** | 0 | .132/.173 | .475 | 440 |
| TF-IDF word | .412 | .604 | .733 | 1.000 | .604 | 0 | .366/.412 | 1.358 | 440 |
| AST similarity | .254 | .369 | .467 | .538 | .369 | 0 | .097/.110 | 4.101 | 441 |
| Normalized bound subsumption | **.570** | .621 | **.818** | 1.000 | .621 | 0 | .135/.150 | 4.161 | 441 |
| Full SMT scan | .897 | 1.000 | 1.000 | 1.000 | .324 | 627 | 49.073/60.662 | .018 | 450 |
| Bound prefilter + SMT | .897 | 1.000 | 1.000 | 1.000 | .621 | 512 | 37.268/58.606 | 4.319 | 450 |
| Frozen E5 | .415 | .883 | .700 | .846 | .883 | 0 | 19.691/22.030 | 10,375 | 2,140 |

**How to read the SMT rows:** ordinary R@10 uses the ranking *after the full scan* and is an oracle upper bound for this corpus. `Verified R@B` uses the logged **pre-verification candidate order** and a hypothetical first-B check budget against complete qrels. Thus the full scan has R@10=1.000 but Verified R@10=.324; it does not achieve perfect recall with ten checks. The budget chart shows (B\in\{1,5,10,20,50,100\}\). The full-scan mode makes 627 solver calls (684 ms inside `check()`), while normalized bound proofs reduce that to 512 calls (588 ms). This is 115 fewer calls, about 18.3%, and P50 falls from 49.1 to 37.3 ms. The in-process cache has **zero hits** on unique ordered pairs; savings here come from sound bound proofs, not cache reuse. End-to-end P95 is nearly unchanged. For all methods without an SMT stage, `Verified R@B` is an offline oracle calculation of what first-B verification *would* find, not a measured solver pipeline latency.

![Baseline quality and latency](figures/baseline_quality_latency.png)

![Verified Recall by check budget](figures/verification_budget.png)

The normalized constraint proof is sound but incomplete: on the 396 held-out within-family directed pairs, it proves 115 of 148 true forward implications (77.7% recall, 100% precision against Z3 labels); 70.96% of *all* pairs remain unresolved by this proof alone. It never interprets lack of a proof as `INCOMPARABLE`. A complete direction classifier needs SMT. Z3 has 100% agreement with labels it generated by construction, which is not an independent accuracy estimate; cvc5 supplied only the 80-check cross-solver sample.

## Examples and failure modes

- Query `logic_04_06`: `x >= -3 and x <= 1 and y >= -2 and y <= 5` (real domain). BM25 finds 1 of 2 forward-relevant documents in top 10. The missing document `logic_04_10` contains a disjunction: an `x` interval or a `y` interval. The query entails it via the `x` branch, but token overlap is not enough to recover it. The SMT reranker finds both.
- Query `logic_05_06`: `x >= 1 and x <= 5 and y >= 5 and y <= 12` (integer domain). BM25 finds 1 of 2; frozen E5 finds both, including the disjunctive `logic_05_10`. This is a local example, not evidence that E5 is better overall: BM25 has higher aggregate forward R@10 (.917 versus .883).
- Normalized bounds put guaranteed implications early and yield better first-hit MRR than BM25 (.818 versus .719), but miss implications requiring disjunctive reasoning and have lower total R@10. This is a useful exact-proof/coverage tradeoff rather than a complete symbolic search solution.

## Research assessment

1. **Gap:** The [literature review](../../research/logic/literature_review.md) finds prior work on order/box embeddings, asymmetric entailment retrieval, neural-symbolic reranking and implication-indexed solver caching (especially GreenTrie). The unproven potential gap is *equal-budget candidate ordering for SMT-verified arithmetic implication*, with strong symbolic baselines. Do not claim a new geometric method yet.
2. **Dataset:** Automatic labelling is workable in the restricted grammar: all 3,300 pair labels are decided by Z3, and a cross-solver sample agrees. Real-formula ingestion and licence provenance remain undone. OOD changes one structural feature but still derives from the same generator. A shallow classifier using only formula lengths and atom counts gets 0.432 held-out relation accuracy, versus 0.318 majority, revealing shortcut signal. Family-specific constants also make the 36-document corpus easy for BM25.
3. **Symbolic strength:** A precompiled, normalized half-space baseline runs at the same submillisecond scale as BM25 (.135 versus .132 ms P50 in this one run) and can prove 115 held-out true implications without SMT. Adding sound proofs before SMT saves calls. Neither method is a production-grade GreenTrie/linear-constraint index; stronger incremental/cached symbolic comparisons remain necessary.
4. **ML utility:** No training was performed. Frozen E5 does not beat BM25 on forward R@10 and is much slower here. There is no empirical basis yet for a box-embedding model. A larger, structurally diverse, fully labelled corpus might still justify learned candidate ordering if it reduces solver calls at matched verified recall.
5. **Risks:** Template/length shortcuts; small test size and no confidence intervals; no real-source licence inventory; incomplete symbolic proof for disjunctions; domain/type mapping mistakes outside the fixed `x,y` signature; timeout-induced UNKNOWN in harder formulas; resource growth of all-pairs qrels; and possible novelty overlap with GreenTrie, NS-IR, Order Embeddings and query boxes. The current report does not assess arbitrary Olympiad problem equivalence.

**Next decision:** continue only as a **budgeted SMT-verified retrieval/dataset** research question. First obtain provenance-cleared real arithmetic formulas, add many more independent structures and a harder complete-qrel retrieval corpus, implement a proper normalized constraint index with incremental SMT/cache, and prespecify matched-budget tests. If the symbolic baseline remains better in both verified recall and latency, prioritize the symbolic system and stop the planned box-model training. H1–H4 remain unconfirmed; the [future evaluation protocol](../../research/logic/evaluation_protocol.md) defines tests for them.

## Validation

The final local non-browser suite passed **121 tests**; Ruff lint and formatting passed across the repository, including the notebook. The notebook executed all five code cells in order. All Parquet, source, result and cross-split audit checksums match their manifests. One upstream Starlette/httpx deprecation warning remains unrelated to this research branch. The exhaustive leakage audit was rerun after final data generation.

## Reproduction and isolation

Run from the repository root with Python 3.11+ and `pip install -e ".[logic,test,lint]"`. Run `python scripts/run_logic_feasibility.py --skip-e5` for the CPU-only pipeline; omit `--skip-e5` only if `[dense]` is installed and the pinned E5 checkpoint is already local. Then run `python scripts/audit_logic_leakage.py`, `python scripts/build_logic_notebook.py`, and `python -m pytest -q tests/test_logic_stage13.py`. The notebook was executed sequentially from project root. [Config](../../configs/logic.yaml), [manifest](../../data/logic/manifest.json), versioned Parquet, CSVs and figures are sufficient to review this run. No model weights, original MathNet data, official qrels, previous benchmark result or production component was changed. No new release was made.
