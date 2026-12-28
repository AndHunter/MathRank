# MathRank v1.0.0 — technical synthesis

## Scope and evidence

MathRank studies retrieval of mathematical problem statements, where lexical similarity and mathematical equivalence diverge. This report synthesizes the completed research; it does not rerun or alter the frozen Stage 9 evaluation. The [experiment manifest](final_experiment_manifest.json) fixes 15 configurations, data revisions, code and checkpoint hashes before official qrels were opened. The [metrics manifest](final_metrics_manifest.json) records output checksums. The common corpus has **117,088 documents**, and the same **15,000 queries** are scored separately against easy, medium and hard published qrels. Source results: [final_results.csv](final_results.csv), [paired ablations](final_ablation.csv), [case analysis](error_analysis.md).

The official relevance labels are generated and machine-verified, not expert-complete. A missed hard gold may coexist with a retrieved valid equivalent. Query-level paired intervals measure uncertainty over this set of queries; they do not capture another dataset release or training seed. The public 48-prompt demo has no qrels and is not included in the benchmark.

## Main result

| System | Easy R@10 | Medium R@10 | Hard R@10 | Hard R@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 68.97% | 50.12% | 10.46% | 27.57% |
| Math BM25, notation normalized | 76.15% | 54.31% | **18.75%** | 35.85% |
| Frozen E5 | 76.01% | 60.56% | 1.45% | 5.51% |
| E5-A, random negatives | 84.15% | 64.69% | 3.73% | 13.36% |
| E5-B, hard negatives | 13.85% | 6.68% | 0.31% | 1.18% |
| E5-C, mixed negatives | 30.81% | 15.22% | 0.80% | 3.60% |
| Symbolic | 20.36% | 6.95% | 5.09% | 9.63% |
| Full hybrid | 32.47% | 12.87% | 4.21% | 27.25% |

Math BM25 exceeds ordinary BM25 on hard R@10 by **8.29 percentage points** with paired 95% bootstrap CI **[7.74, 8.85]**. Its tokenizer preserves mathematical operators, relation signs, LaTeX commands and restrictions. This is evidence that the tested tokenization and notation normalization are useful together on the pinned benchmark. It does **not** isolate which individual token rule caused the gain, nor imply that a sparse method will always beat a dense one.

![Official quality by tier](../docs/assets/official_tiers.png)

## Why do standard embeddings struggle here?

Frozen E5 returned the published hard gold in top 10 for **1.45%** of queries, while E5-A reached **3.73%**. In the case analysis, Math BM25 retrieved a hard gold within top 10 when E5-C did not on **2,738** queries; E5-C did so when Math BM25 did not on **46**. These observations show difficulty for the specific embeddings and training setup on this hard tier.

A plausible explanation is that embedding objectives reward broad semantic and topical similarity while a mathematical relation, operator, domain or quantifier may determine equivalence. Another possibility is mismatch between the controlled training transformations and olympiad-style reformulations, exacerbated by long or multilingual statements. **These mechanisms are hypotheses**, not separately identified causal effects in this experiment. A diagnostic would use expert-verified minimal pairs with one controlled mathematical edit, multiple seeds, and paired representation analyses. The official qrels alone cannot determine what internal feature a vector encoded or ignored.

![Frozen and fine-tuned E5](../docs/assets/e5_encoders.png)

## Why did 100% controlled symbolic retrieval not transfer?

On the controlled `original_120` dev set (120 queries, 360 documents), Symbolic and Full Hybrid both reached 100% Recall@10. On official hard qrels, Symbolic reached **5.09%** and Full Hybrid **4.21%**. The dev transformations are deliberately programmatically verifiable algebraic forms; many olympiad conditions require context, quantifiers, diagrams, or reasoning beyond the bounded parser. In the official diagnostic, Symbolic hard R@10 was **9.87%** for fully parsed queries and **0%** where no supported expression was parsed. That association is consistent with parser coverage being a limiting factor, but it does not prove that adding parser coverage alone would recover the missing golds. The two datasets have different document counts and label construction; their percentages are displayed separately and are not a paired estimate.

![Controlled dev and official hard](../docs/assets/dev_vs_official.png)

## Why did hard-negative training not improve the official benchmark?

The Stage 7 E5-A random-negative and E5-B hard-negative conditions used equal compute budgets and the same positive groups. Their official hard R@10 values were **3.73%** and **0.31%**. The paired difference B–A was **−3.43 pp [−3.73, −3.13]**; B was also below frozen E5 by **−1.15 pp [−1.34, −0.97]**. Stage 7 dev behavior was mixed: B exceeded A on one supplemental set but not on the original or holdout sets. Thus the intended H2 gain is not supported on the official benchmark.

Potential mechanisms include a mismatch between mined hard negatives and the official reformulation distribution, false-negative risk despite verification boundaries, or training dynamics that over-specialized controlled features. The current runs do not distinguish these explanations. Detailed label provenance and training controls are in [training_dataset_report.md](training_dataset_report.md) and [training_report.md](training_report.md); claiming one specific failure cause would exceed the evidence.

## Why did the more complex hybrid lose?

The hybrid combines Math BM25, E5-C and Symbolic top lists through RRF, then applies CatBoostRanker to a fixed candidate pool. Its official hard R@10 was **4.21%**, below Symbolic by **0.88 pp [−1.24, −0.53]** and below Math BM25 notation by **14.53 pp**. Its P95 query latency was **371.46 ms**, versus **16.92 ms** for Math BM25 notation in the recorded benchmark. Gold was present in the fixed 200-candidate pool for **37.05%** of hard queries, so candidate recall set a ceiling; reordering could still fail even when gold was present. The error audit counted **2,681** queries where the hybrid lost a hard top-10 hit of a component and **898** where the reranker hurt RRF versus **223** where it improved it.

These are measured outcomes, not a proof that CatBoost, RRF, or any single feature is intrinsically unsuitable. E5-C's low official quality likely made fusion less robust, but this was not isolated as a causal intervention. The comparison to Math BM25 was a post-run perspective on the strongest standalone method, and the original H4 criterion was not met. Same-pool reranker ablations and their confidence intervals are in [final_report.md](final_report.md).

![Ablation intervals](../docs/assets/ablation.png)

![Quality and latency](../docs/assets/quality_latency.png)

## Error cases and interpretation

The [case table](final_error_examples.csv) stores actual query IDs, texts, published hard golds, and gold ranks for each method. For `apm_0e71f2`, Math BM25 notation placed the hard gold at rank **5**, E5-C and Symbolic missed top 100, and Full Hybrid placed it at **80**. For `arg_2009_13ed23`, E5-C placed the hard gold at rank **4**, while Math BM25 notation and Full Hybrid missed top 100. For `apm_1990_c222d1`, Math BM25 notation placed gold at **5** but Full Hybrid at **42**. These are examples of published-gold ranking, not full mathematical adjudication of every retrieved result. The chart below intentionally displays IDs and ranks without reproducing the upstream problem text.

![Real retrieval cases](../docs/assets/retrieval_cases.png)

The [error audit](error_analysis.md) reports **2,445** cases where Full Hybrid's top result was a benchmark-generated near miss and published hard gold was not in top 10. The near-miss designation follows the dataset generator's ID convention, not independent expert proof. Math BM25 raw and notation had different top-10 lists on **3,218** queries despite similar aggregate scores, illustrating why per-query artifacts are retained.

## Research conclusions and next questions

1. The tested mathematics-aware tokenization produced the strongest official hard R@10 among frozen configurations at moderate latency. This supports a practical sparse baseline for the public demo.
2. The controlled symbolic benchmark was too narrow to justify olympiad transfer claims. Coverage and full-condition reasoning need separate validation.
3. Hard negatives and a more complex hybrid did not improve the official hard result under their tested settings. Negative results are retained; they should guide, not be hidden from, follow-up work.
4. The post-benchmark decision to serve Math BM25 is an engineering choice based on the completed test, **not** an independently evaluated new model selection.

Useful follow-up studies require a new, expert-reviewed and contamination-audited test set; multiple training seeds; controlled operator/constraint minimal pairs; verified multilingual equivalents; parser-coverage interventions; and candidate-recall diagnostics before reranker changes. These are research questions, not completed project claims.

## Stage 12 engineering and research status (v1.0.1)

The immutable Stage 9 metrics above remain the scientific result. Broad Ruff formatting, a complete-code CI gate, coverage reporting, a tiny offline retrieval smoke run, a clean-clone service guide, and a self-hosted public Compose profile improve engineering reproducibility. Exact final experiment source bytes remain at tag `v1.0.0`; its freeze pins 21 file hashes, 17 of which differ in the formatted v1.0.1 tree. [The code audit](code_audit.md) and [reproducibility guide](../docs/reproducibility.md) explain this distinction. Neither a new model nor a new official-test selection was performed.

An [independent benchmark annotation pilot](../docs/independent_benchmark.md) now offers 12 authored draft queries and 36 pair judgments with separate equivalence and method-similarity questions, two-reviewer validation, agreement statistics, adjudication queue and family-level split logic. **It has zero expert-verified queries at release time** and no metric should be reported from it. Human annotation, cross-corpus leakage review and a larger fixed judged pool must precede the proposed 200–500-query study and any multi-seed encoder fine-tuning.

![All 15 frozen systems across tiers](../docs/assets/all_15_recall.png)

![Negative mining ablation](../docs/assets/negative_mining.png)
