# MathRank

[![Version](https://img.shields.io/badge/version-1.0.1-146b68)](CHANGELOG.md) [![CI](https://github.com/AndHunter/MathRank/actions/workflows/ci.yml/badge.svg)](https://github.com/AndHunter/MathRank/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**Mathematical problem retrieval, from controlled experiments to a versioned search service.** MathRank compares lexical, mathematics-aware, dense, symbolic, and learning-to-rank methods for finding equivalent problem statements. Its final benchmark evaluates **15 frozen configurations on 117,088 documents and 15,000 shared queries** from MathNet-Retrieve. Math BM25 with notation normalization reaches **18.75% hard Recall@10**, versus **10.46%** for ordinary BM25: **+8.29 percentage points** (paired 95% bootstrap CI **[7.74, 8.85]**). Three E5 encoders were actually fine-tuned; hard-negative training and the full hybrid did not improve on the strongest sparse baseline.

[Русская версия](README.ru.md) · [Local demo](#production-api-and-demo) · [Technical report](reports/technical_report.md) · [Full results](reports/final_results.csv)

**Main result:** Math-aware BM25 raised official hard Recall@10 from **10.46% to 18.75%** on the pinned MathNet-Retrieve benchmark. The hard-negative E5 and full hybrid results were worse; both are reported below.

![Working MathRank web demo](docs/assets/demo.png)

**Quick start (CPU, original CC0 demo corpus):**

```bash
python -m pip install -e ".[serve]"
python scripts/reproduce.py service
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8000/`. This is a local address; no public demo is currently hosted. [Public hosting configuration](docs/public_deployment.md) is available for operators.

![Research and serving architecture](docs/assets/architecture.svg)

## Problem statement and research objectives

Equivalent math questions can look very different in ordinary text. Changing one relation, operator, domain restriction, or quantifier can also make near-identical statements non-equivalent. MathRank asks which retrieval methods distinguish these cases, how reliably controlled algebraic findings transfer to olympiad-style problems, and what quality and latency trade-offs arise in a deployable service.

The study tests five [predefined hypotheses](docs/research_hypotheses.md) across sparse tokenization, variable normalization, hard-negative contrastive learning, symbolic structure, and two-stage ranking. No model selection or tuning used the official MathNet-Retrieve test before the frozen final run. The public service uses Math BM25 because it performed best on the final hard Recall@10 among tested configurations. **That post-benchmark service choice has not received a new independent quality evaluation.**

## Architecture

The research pipeline audits source data, removes potential overlap with *all* retrieval families, creates independent train/dev splits, and stores raw and processed text separately. Classical methods, frozen dense encoders, controlled E5 fine-tunes, and a bounded symbolic parser provide standalone retrieval. The hybrid combines fixed top-100 candidate lists through RRF, then applies CatBoostRanker to the same fixed pool used for reranker ablations. The FastAPI demo loads separately versioned indexes over original CC0 example prompts; it has no official qrels.

See [architecture](docs/assets/architecture.svg), [model card](docs/model_card.md), and [API documentation](docs/api.md).

## Dataset, methodology, and leakage prevention

- [MathNet](https://huggingface.co/datasets/ShadenA/MathNet) supplies source problems for auditing and training construction. [MathNet-Retrieve](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve) supplies the frozen official retrieval corpus and easy/medium/hard qrels. Revisions and SHA-256 values are pinned in [data/manifest.json](data/manifest.json). Their dataset pages specify CC BY 4.0, with upstream rights caveats for individual olympiad problems; see [dataset documentation](docs/datasets.md).
- Source problems were compared against **all** retrieval families, including corpus-only families, using IDs, raw and normalized text, and scalable near-duplicate checks. Potential overlaps were excluded from independent train/dev candidates. The original official test was not edited. Counts and limits are in the [leakage report](reports/leakage_report.md).
- Development metrics use programmatically verified controlled algebra qrels. Unreviewed generated olympiad pairs remain in a separate manual-review queue. The final official benchmark uses published machine-generated and machine-verified qrels; these are not expert-complete labels. One shared ranking per query is evaluated against each tier separately. [Evaluation protocol](docs/evaluation_protocol.md) defines Hit@K, Recall@K, MRR, NDCG, and the separate any-equivalent diagnostic.
- Configurations, checkpoints, data hashes, and candidate pools were frozen before opening the official qrels. Paired 95% intervals resample the same 15,000 query IDs 10,000 times. The three tiers share queries and are **not** 45,000 independent observations. [Final experiment manifest](reports/final_experiment_manifest.json) and [metrics manifest](reports/final_metrics_manifest.json) record the audit trail.

## Methods: classical baselines through learning to rank

| Component | Implementation and role |
| --- | --- |
| Classical baselines | Word and character TF-IDF, BM25, and mathematics-aware BM25 with operators, relations, LaTeX commands, numbers, and restrictions preserved. |
| Mathematical structure | Bounded SymPy parsing, canonical signatures, AST features, and a three-state equivalence check: equivalent / non-equivalent / unknown. |
| Dense retrieval | Frozen E5, BGE-M3, and Qwen3 experiments; exact vector search with FAISS or NumPy fallback. Three **trained** E5 variants: A random negatives, B hard negatives, C mixed. |
| Contrastive learning | Equal-budget verified triples and local InfoNCE for A/B/C. Unverified olympiad pairs were excluded from supervised labels. |
| Learning to rank | RRF fusion with a fixed 200-candidate pool and CatBoostRanker trained on disjoint controlled groups. Reranker comparisons reuse the identical pool. |

Implementation and evidence: [classical baselines](reports/baseline_report.md), [symbolic retrieval](reports/symbolic_report.md), [fine-tuning](reports/training_report.md), and [hybrid ranking](reports/hybrid_report.md).

## Official benchmark results

Recall@10 is the fraction of queries whose **published tier-specific gold** appears in the first ten results. Values below are percentages; the same 15,000 query rankings and 117,088-document corpus underlie all three tiers. These are results for this benchmark release, not a SOTA claim.

| Configuration | Easy R@10 | Medium R@10 | Hard R@10 |
| --- | ---: | ---: | ---: |
| Word TF-IDF | 59.51 | 36.05 | 2.03 |
| BM25 | 68.97 | 50.12 | 10.46 |
| **Math BM25 + notation** | **76.15** | **54.31** | **18.75** |
| Frozen E5 | 76.01 | 60.56 | 1.45 |
| E5-A, random negatives | 84.15 | 64.69 | 3.73 |
| E5-B, hard negatives | 13.85 | 6.68 | 0.31 |
| E5-C, mixed negatives | 30.81 | 15.22 | 0.80 |
| Symbolic | 20.36 | 6.95 | 5.09 |
| RRF fusion | 60.85 | 33.32 | 8.71 |
| Full hybrid | 32.47 | 12.87 | 4.21 |

The [source CSV](reports/final_results.csv) contains all **15** configurations and every recorded metric. See [final report](reports/final_report.md) for all tiers and [hypothesis decisions](reports/hypotheses_summary.md) for predefined success criteria.

![Official recall across tiers](docs/assets/official_tiers.png)

![All 15 configurations](docs/assets/all_15_recall.png)

### Ablation study and error analysis

Math BM25 improves on BM25 by **+8.29 pp** hard Recall@10, 95% CI **[7.74, 8.85]**. Canonicalizing variables instead of keeping notation *reduces* hard R@10 by **2.64 pp** versus raw Math BM25. E5-B hard negatives underperform the equal-budget E5-A random-negative control by **3.43 pp**. The full hybrid loses **0.88 pp** to standalone symbolic retrieval and **14.53 pp** to Math BM25 notation on hard R@10. These are paired comparisons on this test; the three fine-tunes used one training seed.

![Paired ablations](docs/assets/ablation.png)

![Negative mining strategies](docs/assets/negative_mining.png)

![Notation normalization](docs/assets/notation_normalization.png)

![Quality and comparable compute](docs/assets/quality_compute_comparable.png)

The controlled 120-query dev set gave symbolic and hybrid retrieval 100% Recall@10. On official hard qrels they scored 5.09% and 4.21%. These panels use different corpora and labels, so the gap describes a **transfer failure**, not a paired effect estimate. In the official test, sparse retrieval found hard gold at top 10 where E5-C did not on 2,738 queries; the reverse occurred on 46. Fusion/reranking lost a component's hard top-10 hit on 2,681 queries. The [error report](reports/error_analysis.md) documents near misses and cases where the same aggregate score hides different rankings.

![Controlled dev and official benchmark](docs/assets/dev_vs_official.png)

![Real retrieval cases](docs/assets/retrieval_cases.png)

### Limitations

Published qrels are generated and machine-verified, may omit valid equivalents, and are not an expert ground truth. Near-miss labels rely on the benchmark generation procedure. Source problems may have appeared in encoder pretraining. Symbolic parsing covers only supported formula types; many olympiad statements need full natural-language reasoning. Dense fine-tunes used a single seed and controlled algebra triples; their official results do not isolate every possible training cause. The 48-prompt public demo is a usability sample, **not** a relevance benchmark. No commercial use, real user adoption, or general superiority is claimed.

## Production API and demo

The CPU profile runs Math BM25 as primary and Symbolic as an alternative. Frozen E5 and Hybrid + CatBoost are optional when pinned local weights and their dependencies are present. The interface at **`http://127.0.0.1:8000/`** supports problem text, LaTeX preview, sample queries, top-K, method selection, side-by-side rankings, and actual API timings. The ranking score is **not** a probability of mathematical equivalence and is not comparable across methods.

```bash
python -m pip install -e ".[serve]"
python scripts/build_index.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

For Docker: `docker compose up --build -d`, then open the same local URL. Docker binds to `127.0.0.1` by default. [Deployment guide](docs/deployment.md) covers index lifecycle and optional models; [API reference](docs/api.md) includes request and response examples.

## Installation and reproducibility

Python **3.11** is recommended for the pinned CPU Docker image. Run commands from the repository root. Full research reproduction requires sufficient disk/RAM and a separate, explicit download of pinned upstream datasets and model weights; these are **not** in Git. Consult each source's license and attribution before redistribution.

```bash
python -m pip install -e ".[test,serve,lint,research]"
python scripts/reproduce.py smoke
python -m pytest -q tests --ignore=tests/e2e
ruff format --check .
ruff check .
```

For research, install `.[research]` and run named stages with `scripts/reproduce.py`: `data`, `classical`, `symbolic`, and `mining`. Dense inference additionally needs `.[dense]`, fine-tuning `.[training]`, and hybrid ranking `.[ranking]`. Use `--dry-run` to list commands. The sealed official stage needs tag `v1.0.0`, external pinned artifacts, and an explicit `--allow-official` flag. The [reproducibility guide](docs/reproducibility.md) explains the clean-clone procedure, Windows commands, resource needs and the historical code-hash boundary. The final benchmark is a **reproduction command**, not a tuning loop. Regenerate publication figures from saved CSVs with `python scripts/build_release_figures.py` and `python scripts/build_portfolio_figures.py`. The [research log](docs/research_log.ru.md) retains stage-by-stage artifact paths. A [new independent benchmark](docs/independent_benchmark.md) has an unreviewed 12-query annotation pilot; it does not yet support new quality claims or fine-tuning.

See also the [Stage 12 report](reports/stage12_report.md), [code audit](reports/code_audit.md), [interview Q&A](docs/interview_questions.md), [citation file](CITATION.cff), and [self-hosted public deployment guide](docs/public_deployment.md).

## Project documents and release

[Technical report](reports/technical_report.md) · [Release validation](reports/release_report.md) · [Dataset documentation](docs/datasets.md) · [Model card](docs/model_card.md) · [Deployment](docs/deployment.md) · [Portfolio notes](docs/portfolio.md) · [Changelog](CHANGELOG.md) · [License](LICENSE) · [v1.0.0 release](https://github.com/AndHunter/MathRank/releases/tag/v1.0.0).

## MathRank Logic: separate research study (stages 13–16)

**Question.** Can ranking candidates by likely logical implication and verification cost increase the number of **confirmed** results under a short wall-clock budget? For typed formulas over a shared source-model variable domain, a document `d` is relevant to query `q` when `q ⇒ d`, checked by asking whether `q ∧ ¬d` is UNSAT. This is directional: `d ⇒ q` need not hold. A SAT model is a counterexample; UNKNOWN is unresolved, never a negative label. This study concerns formal arithmetic constraints, **not** equivalence of natural-language Olympiad problems. The [formal formulation](research/logic/problem_formulation.md), [cost-aware hypothesis](research/logic/cost_aware_retrieval.md) and [literature review](research/logic/literature_review.md) define its scope.

**Data and method.** Stage 13 used 300 generated formulas in 25 families to establish a solver-labelled feasibility pilot. Stages 14–16 used the [2025 SMT-LIB non-incremental release](https://zenodo.org/records/16740866). Selection requires an explicit **file-level CC BY 4.0** declaration; the release itself says each benchmark's contributor and licence are specified in its file metadata. Original archives are excluded from Git. Generated local Parquet retains each selected source path, attribution and file licence; the committed [real-data audit](reports/logic/real_data_report.md), [multi-source audit](reports/logic/multisource_report.md) and [manifest](data/logic_real/manifest.json) document selection and archive hashes. Repository code is MIT-licensed; that does not replace the source benchmarks' licences.

Formulas were split by source-origin family, with normalized duplicate checks across splits. Within a source model, variables retain one typed identity; variable names in unrelated files are **not** assumed to correspond. Evaluation pools received complete directed SMT labels before Recall was computed. The [Stage 16 protocol](research/logic/stage16_preregistration.md) was committed before either seal was opened. Frozen BM25, a fixed BM25/AST cost proxy, and two symbolic indices were evaluated at 5, 10, 20, 50 and 100 ms. Request preparation, ranking and live solver calls count toward the time budget; index construction and cold process startup are reported separately. Twenty randomized method-order timing repeats used development data only. Random and label-aware Oracle rankings are diagnostics, not deployable candidates.

| Stage | Evidence | Outcome |
| --- | --- | --- |
| [13](reports/logic/feasibility_report.md) | 300 synthetic formulas; 36-document pilot retrieval test | Directed SMT labelling worked, but the visible synthetic pilot and strong BM25 result did not justify a learned box model. |
| [14](reports/logic/stage14_report.md) | 650 real QF_LIA formulas split 204 train / 335 dev / 111 sealed test; 20,000 fully checked dev pairs in the pilot pool | Oracle headroom appeared, but short-budget gains over strong baselines were uncertain. QF_LRA yielded no eligible verified evaluation pool. |
| [15](reports/logic/stage15_report.md) | 335-document dev pool; 111,890 fully checked pairs, 365 implications, 140 positive queries | All native positive relations came from **one generator, SMPT**, despite auditing other generators. Stronger symbolic indexing did not beat the frozen BM25 pipeline at matched short wall time. Source-diverse training was withheld. |
| [16](reports/logic/stage16_report.md) | One frozen assessment of 111 previously unseen SMPT formulas: 12,210 fully decided pairs, 539 implications, 101 positive queries | BM25 led the frozen pipelines at 20 ms. Ten prespecified Dartagnan files yielded **zero eligible formulas** under the fixed checks, so **no cross-generator score** is available. |

**Sealed Stage 16 result, Verified Recall:**

| Frozen method | 20 ms | 50 ms | Hit@1 without time limit |
| --- | ---: | ---: | ---: |
| BM25 | **0.831** | **1.000** | 0.079 |
| BM25 + fixed AST cost proxy | 0.518 | **1.000** | 0.168 |
| Stage 14 Symbolic | 0.161 | 0.465 | 0.198 |
| Stage 15 Strong Symbolic | 0.126 | 0.454 | **0.238** |

The [full result CSV](reports/logic/final_smpt_results.csv) and [family breakdown](reports/logic/final_family_results.csv) contain all budgets and metrics. **This is a negative result for the frozen end-to-end symbolic pipelines, not proof that lexical retrieval reasons better.** Profiling found an extra, discarded query-signature compilation in both symbolic timing paths: its dev median was 41.5 ms for the strong index, versus 4.1 ms for ranking. A [dev-only diagnostic](reports/logic/unused_signature_diagnostic.csv) confirmed unchanged ranking after omitting it, but the sealed result was **not rerun or corrected**. A fair confirmatory comparison of a repaired pipeline needs a new sealed test. The test only transfers to unseen **SMPT origin families**, not an independent generator; Dartagnan cannot supply the missing cross-domain evaluation. QF_LRA, larger/harder solver costs and arbitrary mathematical prose remain outside the verified conclusion.

**Research decision.** No new neural model, logistic model, CatBoost model or budget-aware ranker was trained in stages 13–16; Frozen E5 was used for inference only in earlier pilots. The proposed learned probability/cost score was not estimated. The present evidence does not justify further model complexity. Obtain native positive implications from another independent generator, fix the symbolic query path and preregister a new held-out comparison before revisiting learning. See the [technical conclusion](reports/logic/final_research_report.md). This branch does not change MathRank v1.0.1, the production service or its published equivalence results.

**Reproduce and verify.** From the repository root, install the two logic extras and run the read-only artifact check. It verifies published hashes, seals, counts and all 20 dev timing repeats; it also checks ignored source archives and pair-level Parquet when those are present locally. The pinned QF_LIA/QF_LRA archives can be downloaded separately. A full regeneration needs a **separate scratch checkout** and the resource/time budget described in the [Stage 14](reports/logic/stage14_report.md), [Stage 15](reports/logic/stage15_report.md) and [Stage 16](reports/logic/stage16_report.md) reports. The sealed evaluation command is deliberately one-shot and refuses to overwrite the committed result; do not use that spent test to choose parameters.

```bash
python -m pip install -e ".[logic,logic-real,test,lint]"
python scripts/verify_logic_publication.py
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

For fresh data preparation in a scratch checkout, run `python scripts/download_logic_real.py`, `python scripts/audit_logic_archives.py`, `python scripts/prepare_logic_real.py`, `python scripts/prepare_logic_multisource.py`, `python scripts/probe_logic_sources.py` and `python scripts/label_logic_multisource.py` in that order. The [frozen Stage 16 report](reports/logic/stage16_report.md) gives the subsequent sealed-labelling, one-time evaluation, dev timing and profile commands. Raw SMT-LIB archives, external model weights and complete pair-level Parquet are intentionally not committed.
