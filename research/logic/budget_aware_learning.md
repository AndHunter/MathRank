# Budget-aware learning to rank: Stage 15 protocol

## Hypothesis

For a fixed query and candidate document, define

\[
p_\tau(q,d)=P(Y=1,\ T\leq\tau\mid q,d),
\]

where `Y=1` means `q ∧ ¬d` is UNSAT under an explicit shared variable/type mapping, and `T` is **total** verification time, including SMT conversion, solving, and counterexample handling. A timeout is censored: it does not mean `Y=0`. The proposed ranking score is

\[
s(q,d)=\frac{\hat p_\tau(q,d)}{\widehat{E}[\min(T,\tau)]+\varepsilon}.
\]

This is a research heuristic, not a proven optimal scheduling rule. It may fail when solver calls share state, costs are correlated, estimates are miscalibrated, or ranking itself consumes the budget. A future study must fix `τ`, `ε`, feature definitions and model family on development data before opening either sealed test.

## Training gate and label policy

The Stage 15 dev evaluation has 140 native positive queries and 111,890 complete directional SMT checks, but all natural positive relations come from **one SMT-LIB generator, SMPT**. Bromberger and c-inference provide distinct real source files but no established native cross-file implication mapping. Shared variable spellings across their independent tasks do not establish semantic identity. The Dartagnan source is sealed by file hashes and is not labelled or inspected by a solver. Therefore source-diverse positive training data are not yet available. No logistic regression, CatBoost classifier/regressor/ranker, budget-aware ranker or transformer is trained in Stage 15. The corresponding CSV rows explicitly say `not_trained_diversity_gate` rather than reporting fabricated or within-source scores as generalization evidence.

To reopen the gate, establish at least two independent generators with native, non-tautological positive relations and complete evaluation pools. Group train/dev by originating formal task; reserve a previously unseen generator for test. Do not mix source-native relations and programmatically created subformula/weakening relations in the main estimate. A transformed pair may be used for a separate diagnostic only after SMT proof and provenance are recorded.

## Prespecified model inputs and validation when the gate opens

Candidate features may include BM25 and TF-IDF scores; AST similarity; normalized-constraint overlap and subset indicators; typed variable count and overlap; constraint count; AST size and depth; operator counts; coefficient statistics; and query–document structural differences. Inference must never use pair SMT outcome, measured pair time, source status, qrels, family ID, or any proxy derived from evaluation labels. A cost target should use censored regression or survival modelling for timeouts, never treat them as zero-cost or negative examples. For each fixed deadline `τ`, fit `pτ` on training source families and calibrate it on held-out families. Fit `E[min(T,τ)]` separately; assess error and calibration by source and cost band.

Compare logistic regression, CatBoostClassifier, CatBoostRegressor, CatBoostRanker and the proposed budget-aware score only after this gate. Use group validation by source family, multiple seeds for stochastic fitting, paired cluster confidence intervals, and live end-to-end timing at 5, 10, 20, 50 and 100 ms. The strongest sound symbolic index and a BM25 cost proxy are required baselines. Oracle Ranking is privileged diagnostic only. Report warm query time, cold index build, RAM and solver calls separately. If a learned method cannot beat the strongest symbolic method on several independent sources at a matched wall-clock budget, stop increasing model complexity.

## Source and symbolic context

The [official SMT-LIB portal](https://smt-lib.org/benchmarks.shtml) links to the [2025 archive record](https://zenodo.org/records/16740866), where benchmark-specific source and licence metadata are stored in files. Stage 15 accepts explicit file-level CC BY 4.0 only. Its exact-atom trie is inspired by the search principle of [GreenTrie](https://arxiv.org/abs/1501.07174), but does not implement GreenTrie's implication graph or full L-Trie.
