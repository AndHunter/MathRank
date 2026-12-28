# Code audit — Stage 12

## Scope and evidence

Audited the tracked repository (454 files, 82.85 MB before Stage 12 changes), `src/`, `scripts/`, tests, Docker context, documentation and manifests. The largest tracked files are historical per-query prediction reports (about 9–11 MB each), not raw datasets or model weights. `data/raw/`, Parquet, indexes, caches, checkpoints, `.env*`, `tmp/` and test artifacts are ignored; Docker excludes research reports/data and includes the small licensed demo corpus. Scanning tracked text found no private-key header, GitHub/Hugging Face token pattern, or absolute Windows/Linux home path. This pattern scan cannot prove absence of all credentials; review new files before every push.

## Architecture and quality

`src/preprocessing` handles text/math tokenization and bounded parsing; `src/retrieval` has lexical, dense, symbolic and fusion methods; `src/evaluation` owns metrics and frozen benchmark controls; `src/training` and `src/ranking` own research training; `src/serving` and `src/api` isolate the demo service. The production CPU dependency set is pinned in `requirements-serving.lock`; the `pyproject.toml` ranges remain broad for research. Optional dense/ranking packages are absent from the default Docker image. Runtime imports in some research scripts follow a `sys.path` bootstrap, requiring the narrow Ruff E402 exception documented in `pyproject.toml`.

Ruff initially found 309 E4/E7/E9/F/I issues across scripts, source, tests and notebook code cells, mostly import ordering and compact one-line statements. Formatting and safe autofixes were applied to all Python and notebooks; `ruff format --check .` and `ruff check .` now pass. Formatting changed source bytes but did not intentionally change algorithms, parameters, weights or published results. The 110 existing tests passed after these edits. Static typing is partial: dataclasses and many return annotations exist, but broad mypy/pyright enforcement is not configured. Exceptions are typed in core retrieval/serving paths; several historical batch scripts still use broad process-level error handling and direct `sys.path` setup. There is some repeated manifest/hash/CLI code among stage scripts; consolidating it would change frozen code identity, so it remains for now.

## Historical scripts and reproducibility

`scripts/amend_final_freeze.py`, `_eager.py`, and `_sparse_dot.py` were **one-time pre-qrels Stage 9 migrations**, respectively for a conservative SymPy `NotInvertible` handler, eager feature caching and equivalent sparse dot products. They check the preceding freeze version, an exact allowed source-file change and the absence of official rankings/metrics before migration. They are retained as an audit trail, not normal replay steps. Notebook builders and report writers are historical artifact generators rather than production dependencies. No temporary script was found among tracked files; the ignored local `tmp/` is outside Git/Docker. Removing historical scripts would weaken provenance and is deferred.

The final freeze pins SHA-256 bytes of 21 source files. All 21 match `v1.0.0`; after Stage 12 formatting, 17 differ. Therefore **exact frozen-run verification must use tag `v1.0.0`**, not a new freeze generated from this working tree. This limitation is documented in `docs/reproducibility.md`. Existing experiment CSV/JSON/manifests were not recalculated or rewritten.

## Rights and remaining risks

The MathNet and MathNet-Retrieve cards state CC BY 4.0, with MathNet's explicit caveat that original national-team rights may supersede dataset metadata. The demonstration prompts are independently written, marked CC0-1.0 per record; KaTeX is bundled under MIT. E5, BGE-M3 and Qwen3 model cards list MIT/MIT/Apache-2.0 respectively; their weights are not committed. These metadata checks are not a legal review of each upstream olympiad question. The previously popular MATH competition dataset had a rights takedown and is unsuitable as an automatic replacement for a new public benchmark. New independent problem text and labels require a separate provenance and human-review process.

Open engineering work: add stricter static typing gradually outside the frozen path; standardize research CLI/error handling; reduce copied manifest code only with behavior tests; inspect security/rights of each future public data source. The Stage 12 independent expert benchmark and multi-seed retraining are blocked on verified labels, so no new metric is reported.

## Clean-clone evidence

A separate Windows clone with only `.[serve]` installed ran the offline three-document retrieval smoke and built both 48-document CPU indexes. A separate clone with `.[serve,test,lint,ui-test,research]` passed 90 tests and two browser tests; 13 research tests skipped because their external Parquet/checkpoints or optional Torch/CatBoost stack are not part of a public checkout. The full local research environment passed 114 tests. Docker built and served a real three-result Math BM25 search. The [GitHub CI run](https://github.com/AndHunter/MathRank/actions/runs/52351995883) passed the same lean gates on Linux, including image build and HTTP smoke. These observations verify service and lightweight test reproduction, not a reconstruction of omitted research weights or the sealed final benchmark.
