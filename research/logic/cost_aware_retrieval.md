# Cost-aware retrieval for MathRank Logic (Stage 14)

## Research question and decision rule

Can ranking by both the chance of directional implication and the expected cost of checking it increase **verified recall** within a fixed wall-clock budget? For formulas with one explicit variable/type mapping, a retrieved document is relevant only when `q ∧ ¬d` is UNSAT. An UNKNOWN check is unresolved, not a negative label. Contradictions and tautologies are excluded from the evaluated pool.

The prospective ranking family is

\[
s(q,d)=\frac{\hat P(q\Rightarrow d)}{(\hat T(q,d)+\varepsilon)^\alpha}.
\]

Here `P` must be calibrated on separate development families, `T` must estimate *end-to-end* incremental verification cost on the deployment hardware, `epsilon > 0`, and `alpha` must be fixed on dev before a sealed test. This ratio is a **hypothesis**, not a proven optimal policy: predictions may be miscalibrated, costs change after solver state reuse, and maximizing immediate yield may sacrifice later expensive positives. Query parsing, index construction, ranking, model loading, solver calls, timeouts and cache hits all need separate accounting. A single query's search budget can amortize a reusable index, but cold-start cost must still be reported.

Stage 14 uses a prespecified, untrained BM25/AST cost proxy for an exploratory comparison. It is not labelled `P_hat` or `T_hat`, and it cannot establish that the proposed ratio works. Oracle Ranking has access to full qrels and measured pair cost only to estimate headroom; it is not deployable.

## Related work and positioning

* [GreenTrie](https://arxiv.org/abs/1501.07174) extends Green constraint caching with implication-aware L-Trie indexing and an implication partial-order graph. This makes a simple normalized-atom index a necessary baseline, not a novelty claim. Our implementation uses canonical linear half-spaces, postings, subset checks and incremental SMT. It does **not** implement GreenTrie's L-Trie or partial-order graph.
* [MachSMT](https://pmc.ncbi.nlm.nih.gov/articles/PMC7984560/) learns empirical hardness and pairwise ranking models to predict solver performance. [SMT-Select](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/html/LIPIcs.CP.2026.41/LIPIcs.CP.2026.41.html) studies graph/language representations for selecting SMT solvers. Both target solver choice for a formula; this project targets *which candidate implication to verify first* with a fixed solver.
* [Ranking under tight budgets](https://webis.de/events/tir-12/tir12-papers-final/poelitz12-ranking-under-tight-budgets.pdf) and [Budget-aware Query Tuning](https://arxiv.org/abs/2404.00137) show that ranking work and cost-model calibration belong inside a budget analysis. Their objective and cost units differ from implication verification, so measured SMT checks remain essential.
* [Neural-symbolic IR for negative constraints](https://arxiv.org/abs/2505.22299) provides related evidence that lexical/dense relevance can ignore logic. It does not validate the proposed cost ratio for QF_LIA or QF_LRA.
* The [SMT-LIB benchmark portal](https://smt-lib.org/benchmarks.shtml) points to the [2025 non-incremental release](https://zenodo.org/records/16740866). That record explicitly says that each benchmark's contributor and licence are in its file metadata. Stage 14 therefore accepts only files with an explicit compatible `:license`, recording the URL and source path. The release-wide CC BY indication is **not** substituted for absent file metadata.

## Prespecified evaluation

1. Split source **origin families** before observing pair labels; group parameter variants of the same Petri-net model together. Hash normalized formulas and eliminate duplicates with sealed test priority. Never rank with family IDs, source status, qrels or complexity labels that reveal relevance.
2. Freeze the new test file IDs and hashes. Parse it only to confirm schema and deduplicate, then leave all implication labels and model comparisons for a later stage. Stage 14 reports only dev.
3. Fully check every ordered, non-self query/document pair in the dev pool. Include queries in verified-recall metrics only when every pair is SAT or UNSAT and at least one non-self positive exists. Report all excluded queries and UNKNOWN counts. Do not equate missing qrels with negatives.
4. Compare Random, BM25, frozen pinned E5, AST Similarity, the symbolic index, full exhaustive SMT, the cost proxy and privileged Oracle Ranking on the **same corpus and queries**. The scorer sees only formula text and precomputed syntax; qrels appear only in evaluation and oracle diagnostics.
5. Plot verified recall under SMT-call and measured time budgets, P95 warm/cold latency, RAM and build time. Keep preprocessing/ranking overhead in the time budget. Check solver-result stability on replay.

Proceed to learned ranking only if a material headroom remains versus the symbolic method, verification cost is heterogeneous and the plausible gain exceeds ranking overhead. Otherwise stop or revise the direction. No neural-network training is part of Stage 14.
