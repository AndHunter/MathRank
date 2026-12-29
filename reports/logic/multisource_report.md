# Stage 15: multi-source benchmark audit

## Decision

**A multi-source natural-implication benchmark is not yet established.** Three independent QF_LIA generators are represented in development source files, and a fourth generator is sealed, but all 140 evaluable queries with *native* positive relations come from SMPT. File count and shared variable spellings cannot substitute for documented cross-file semantic correspondence. No generalization claim or source-diverse learning result follows from this audit.

## Provenance and source boundaries

The [official SMT-LIB portal](https://smt-lib.org/benchmarks.shtml) points to the [2025 non-incremental release](https://zenodo.org/records/16740866). The pinned QF_LIA and QF_LRA archive SHA-256 values are in [`data/logic_multisource/manifest.json`](../../data/logic_multisource/manifest.json). Selection requires an explicit **file-level CC BY 4.0** declaration, a QF_LIA or QF_LRA logic header, a SAT status header, one `check-sat`, and at most 250 kB. A header is metadata, not our own SAT proof. Archives and source formulas stay out of Git.

| Generator / application | Eligible SAT-header files ≤250 kB | Selected dev files | Probe result | Native positive-pair mapping |
| --- | ---: | ---: | --- | --- |
| SMPT / Petri-net model checking | 3,825 (separate Stage 14 audit) | 335 established dev formulas | Full pair labelling | Yes, within source model |
| Bromberger / unbounded integer arithmetic stress tests | 631 | 12 | 12 SAT and 12 non-tautological under 700 ms Z3 limits | No. Selected files are independently derived `more_slacked` tasks |
| c-inference / knowledge representation | 21 | 2 | Both SAT; one negation SAT, one UNKNOWN under 700 ms | No documented cross-file mapping |
| Dartagnan / program verification | 10 | **10 sealed** | No solver probe or pair labels | Unopened source-held-out candidate |

These are **four generators**, not four files or four nested folders of SMPT. Bromberger's own file metadata says the `more_slacked` benchmarks transform older CAV/cut-lemmas tasks by splitting each variable into positive and negative parts. That is source-derived provenance, not a MathRank-generated pair or an independent natural relation between two selected files. The [probe CSV](multisource_source_probe.csv) records bounded subprocess checks; no hanging solver can block the audit indefinitely. One c-inference file's negation probe returned UNKNOWN, so its non-tautology was not established and it cannot enter a verified positive pool.

The [new seal](../../data/logic_multisource/unseen_source_test_seal.json) records paths, file hashes, licence and source archive hash for ten Dartagnan files. It contains **no test pair labels or model results**. This is a fixed, unopened candidate source for a later benchmark, not a completed evaluable test: positive relations and complete labels still need to be established at the separate final stage. The Stage 14 seal hash remains `9badcbe906602a477854fd6af15bdabc401bd9714a6e9bf1dfcc02e48f3489ff`; no old test formula or qrel was used. Exact source SHA-256 sets have zero overlap between the Stage 14 seal, the 14 new external dev files, and the ten newly sealed files. A normalized semantic duplicate audit of the unopened Dartagnan formulas has not been performed; this is a prerequisite before final evaluation.

## Native development evaluation

Stage 15 uses **all 335 Stage 14 dev formulas**, without changing Stage 14's 201-document/100-query results. To prevent accidental implications from coincidentally named variables in unrelated formal tasks, Stage 15 gives each source-model family its own typed variable namespace for SMT labels. Within a source model, one variable spelling retains one type and identity; an audit of all 12 source-model families found **zero conflicting sorts** for shared names. The fixed pool has **111,890 ordered non-self pairs**, all checked with Z3: 111,525 SAT with replayed counterexamples, 365 UNSAT implications, zero UNKNOWN. There are **140 queries with at least one confirmed positive**, from 12 source-model families and five SMPT origin families. Queries with zero positives are excluded from macro Verified Recall and counted separately (195). All 365 positives stay within their source-model namespace. The ignored [`native_qrels.parquet`](../../data/logic_multisource/native_qrels.parquet) and its pool digest in [`native_qrels_manifest.json`](../../data/logic_multisource/native_qrels_manifest.json) can be regenerated from the pinned archives; no unchecked pair is treated as negative.

QF_LRA was audited **separately**. At the same 250 kB/file-level-licence rule, only two files have a SAT header (`2017-Heizmann-UltimateInvariantSynthesis`); 53 `2019-ezsmt` files have UNKNOWN headers. Stage 15 checked both SAT-header files in wall-clock-bounded subprocesses with a 700 ms Z3 limit: both returned UNKNOWN, as recorded in the [QF_LRA probe CSV](multisource_lra_probe.csv). Stage 15 therefore has no defensible QF_LRA retrieval results. This remains an explicit cross-logic limitation.

## Implication for learning

The numerical goal of at least 100 positive queries is met **within one generator**. The requested source-diverse condition for training and held-out evaluation is not met. The regression, classifiers and rankers are deliberately untrained. Synthesizing easy subsets of each external file could produce formal positives but would answer a different question; this report does not count them as real cross-file relations. The next data collection step is to obtain source sequences or benchmark metadata that specify a stable variable mapping and yield native positive pairs in at least one additional generator, then fully label those source-specific pools. The Dartagnan seal must remain unopened until a prespecified final stage.
