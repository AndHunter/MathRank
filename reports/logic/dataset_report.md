# Stage 13 synthetic pilot dataset

Generation: `python scripts/run_logic_feasibility.py`; configuration [`configs/logic.yaml`](../../configs/logic.yaml), seed 20261229. This dataset is **synthetic only**. All 300 formulas are project-generated QF_LIA/QF_LRA conditions with explicit `x,y` signature. No SMT-LIB, MathNet or MathNet-Retrieve examples are imported. The manifest pins source/config checksums and dependency versions. Licence/provenance for any future real SMT-LIB formula must be checked per file before ingestion.

| Split | Families | Formulas | Ordered non-self within-family pairs |
| --- | ---: | ---: | ---: |
| train | 15 | 180 | 1,980 |
| dev | 4 | 48 | 528 |
| test | 3 | 36 | 396 |
| structural OOD | 3 | 36 | 396 |

Each family has 12 variants of one pair of bounded variables. Variants include reordered/arithmetically scaled equivalent forms, stricter and weaker bounds, strict inequalities, coefficient changes, a disjunction, and near-miss constraints. OOD adds a coupled `x+y` half-space. All main formulas are satisfiable and non-tautological under their declared domain. Ordered pair labels: 160 EQUIVALENT, 1,034 FORWARD, 1,034 REVERSE, 1,072 INCOMPARABLE; 0 UNKNOWN in the generated set. Independent cvc5 replay of 40 stratified pair examples (80 directed checks) found zero disagreements with Z3. It does not certify every pair independently.

The separate retrieval corpus is the 36 test formulas. Every **same-domain** non-self query-document pair has a Z3 relation in `retrieval_qrels.parquet`: 684 rows. Cross-domain comparisons are ineligible by definition, not negatives. Three queries have no non-self forward positive and are omitted from macro retrieval metrics, leaving 33 queries. The full relation table is retained for audit.

Family IDs do not cross splits; normalized formula text has zero duplicates. The exhaustive audit in `reports/logic/leakage_audit.json` checks 26,208 directed cross-split same-domain comparisons and finds zero implications. This guards the current generated instance only. It does not imply that arbitrary future generators are safe. The post-hoc length/atom-count classifier reaches 0.432 test accuracy (balanced 0.342) versus majority 0.318 (balanced 0.250). Thus superficial features carry signal. Constants and shared templates make family identification easy; do not use this dataset alone to make model superiority or OOD claims.
