# Stage 14 symbolic index

`src/logic/real_index.py` implements a **GreenTrie-inspired**, restricted index: linear affine comparisons are normalized to rational half-space bounds; exact atoms and normalized normals have inverted postings; conjunction subset and bound-strength checks yield sound sufficient implication proofs. A variable bound is checked before a proof is accepted. A per-pair proof cache and an incremental Z3 verifier reuse the antecedent solver context. Z3 handles all final labels and counterexamples. Unsupported Boolean structure receives structural ranking features but no index proof.

This is **not** GreenTrie. It has neither the L-Trie nor the implication partial-order graph described in the [GreenTrie paper](https://arxiv.org/abs/1501.07174), and it does not enumerate all implications among disjunctive QF_LIA formulas. Tests compare every returned proof against direct SMT on controlled formulas. On the fully checked real dev pool, the index certified only **2 true implications**, with **0 false proofs**; its high early Verified Recall comes mainly from candidate ordering, not proof bypass. The per-query cache had no material effect in this single-pass experiment.

| Method | Build time | Verified Recall at 10 calls | Verified Recall at 10 ms | Observed process RSS |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.019 s | 0.407 | 0.386 | ~241 MB |
| Symbolic Index | 7.52 s | 0.633 | 0.632 | ~249 MB |

These are warm-query dev figures from one local run with extracted/replayed SAT counterexamples; common corpus parsing adds about 0.65 s to cold start. At a 10 ms wall-clock limit, the symbolic index leads BM25 by 0.246 on this pool, but the five-family bootstrap interval spans about **−0.003 to 0.659**. The 10-call difference interval is about **−0.001 to 0.648**. Neither is a reliable generalization claim. At 25 ms, the methods are nearly tied (0.952 versus 0.945). Build cost is substantial for a 201-document pool, so it only amortizes over repeated queries. RSS is the process reading during replay, not an isolated index allocation.

The index is stronger than an exact-string baseline in the supported conjunction fragment, yet incomplete for these real disjunctive formulas. A future study needs a more capable Boolean-aware implication index or a faithful GreenTrie implementation before claiming an uneliminated gap to a strong symbolic method. See [budget curves](figures/real_budget_curves.png) and the [complete results](scaling_results.csv).
