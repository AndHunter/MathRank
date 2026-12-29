# Stage 14 real-data audit

## Source and licence

The source is the [SMT-LIB 2025 non-incremental release](https://zenodo.org/records/16740866), reached through the [official benchmark portal](https://smt-lib.org/benchmarks.shtml). Local compressed archives are excluded from Git. `scripts/download_logic_real.py` verifies the published MD5 values; `data/logic_real/manifest.json` pins SHA-256 for both archives and the curation configuration. Every accepted row stores the exact archive path, source record, file SHA-256, source formula, logic, explicit file-level CC BY 4.0 URL, variable/type signature, constraint count, AST size and origin. Missing file-level licence is not inferred from the release-level licence.

| Archive | `.smt2` files | ≤12 kB | Explicit licence ≤12 kB | Licensed SAT header ≤12 kB |
| --- | ---: | ---: | ---: | ---: |
| QF_LIA | 13,306 | 5,870 | 4,294 | 3,039 |
| QF_LRA | 1,753 | 619 | 0 | 0 |

These are reproducible inventory counts from `scripts/audit_logic_archives.py`, not counts of accepted formulas. QF_LRA has 93 explicitly licensed files under 500 kB, but only two have a SAT header. Both are about 162 kB and Z3 returned UNKNOWN after one second in a feasibility check. The separate 2025 incremental QF_LRA archive contains ten very large `hybrid_networks` scripts; this pilot did not ingest them or establish their per-file licences. Consequently **the fully verified pilot covers QF_LIA only**. This prevents a cross-logic performance conclusion and is a reason to expand curation before a confirmatory study.

## Curation and provenance

The fixed selection accepts one-check, non-incremental, file-licensed SMT-LIB scripts with a SAT source header. For train/dev, Z3 also confirms satisfiability and that the negation is satisfiable under a 250 ms timeout; UNKNOWN, contradictions and tautologies are excluded. Test scripts are parsed for schema and normalized-duplicate checks but receive **no solver labels**. The resulting 650 formulas are all distinct source files from formal-system benchmark families (`source_native`); no MathRank-generated transformation or synthetic pair appears in the main evaluation. The selected files attribute generation to **Nicolas Amat, Bernard Berthomieu, Silvano Dal Zilio and Didier Le Botlan**, using SMPT for reachability queries from Model Checking Contest Petri-net instances. This does not imply the formal benchmark generators themselves were handwritten.

| Split | Origin families | Formulas | Role |
| --- | ---: | ---: | --- |
| train | 9 | 204 | Future development only |
| dev | 5 | 335 | Stage 14 exploration |
| sealed test | 4 | 111 | Fixed IDs/hashes; no pair labels |

The origin-family key collapses parameter variants of one Petri-net model, e.g. all FMS instances, before splitting. There are 18 independent origin-family keys in total, but **all accepted files come from the SMPT generator**, so diversity of originating applications is narrower than the family count suggests. Thirteen normalized duplicates were removed with test priority; no origin family or normalized hash crosses splits. The preparation step rejected another 159 selected source files because at least one of licence, source status, parser or nondegeneracy validation failed; this aggregate reason is not a per-cause breakdown. The sealed [test manifest](../../data/logic_real/test_seal.json) records the source IDs and hashes. No result or parameter in Stage 14 is computed on its formulas.

## Fully checked dev pool

The deterministic round-robin sampler chose **201 dev documents and 100 dev queries** from the 335 eligible dev formulas. The entire ordered non-self pool has **20,000 directed checks**: 19,830 SAT non-implications, 170 UNSAT implications and zero UNKNOWN. All SAT outcomes have a model counterexample. Typed symbols with the same name are aligned identically; extra symbols remain independent. There are **zero shared-name sort conflicts**; 3,500 pairs have an identical full typed signature, and **all 170 positives** are among them. This is formal symbol alignment, not an assertion that equally named variables in different applications have the same real-world meaning. Forty-two queries have at least one non-self positive and enter macro Verified Recall; 58 have no positive and are reported separately. Positives are concentrated: CircularTrains contributes 138/170, Kanban 15, FMS 10, HouseConstruction 6 and NeighborGrid 1. This limits claims across mathematical structures despite complete labels.

The exact [dev pool IDs and source paths](dev_pool.csv) and [20,000 pair outcomes/timings](dev_pair_results.csv) are committed as compact CSVs. Source formulas and verification traces live in ignored local Parquet files under `data/logic_real/`; they can be rebuilt from the pinned archives. No official MathNet-Retrieve qrels or MathRank v1.0.1 artifact was touched.
