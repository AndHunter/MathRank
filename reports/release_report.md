# MathRank v1.0.0 — Stage 11 release validation

**Local validation date:** 2026-12-28 (Asia/Yekaterinburg). This report records local release validation before GitHub publication. Remote CI results, if any, must be checked on the [GitHub Actions page](https://github.com/AndHunter/MathRank/actions); they are not inferred from these local checks.

## Delivered

- Rewrote the project entry point in English and added [Russian README](../README.ru.md), preserving the detailed earlier stage log in [research_log.ru.md](../docs/research_log.ru.md).
- Added [architecture](../docs/assets/architecture.svg), six source-driven research figures, a [technical synthesis](technical_report.md), [API reference](../docs/api.md), [dataset documentation](../docs/datasets.md), [model card](../docs/model_card.md), [third-party notices](../docs/third_party.md), [portfolio material](../docs/portfolio.md), [MIT license](../LICENSE), and [changelog](../CHANGELOG.md).
- Added a FastAPI-hosted responsive UI with locally bundled KaTeX 0.16.28, text/LaTeX input, sample problems, method availability, top-K, comparison, source/attribution, ranking score, and actual search durations. The browser test generated [a real screenshot](../docs/assets/demo.png).
- Expanded the separately authored public demo from 24 to **48 CC0 prompts**. The original Stage 10 `problems.jsonl` remains unchanged; the production config now indexes `problems_v1.jsonl`, deterministically built with `scripts/build_demo_corpus.py`. Release corpus SHA-256: `3c6c0f5aeb4435a640fa6c9cbbd09c721a1d5c0deb7c38507c2f857e6015c62c`.
- Updated application and package versions to **1.0.0**. CPU Docker remains independent of research weights, official qrels, paid APIs and GPU.

## Research integrity

The official result payloads were **not** recalculated or edited for this release. `reports/final_results.csv` still matches the recorded SHA-256 `40d97d78154ff66858bc0c9978ccb40f158f908dc739314f79da4db01e734704`; `reports/final_ablation.csv` matches `b5625406c02b6fab8ec308595d79c152c62b15ec019bea077e44a8e70bd84f9b`. The original test corpus and qrels were not used for demo selection or new parameter tuning. All release figures are generated from saved Stage 8/9 results with `python scripts/build_release_figures.py`; the only new performance measurements are service load timings on the authored demo corpus.

Five historical metadata files contained absolute local checkpoint paths. `scripts/sanitize_public_manifests.py` replaced those paths with repository-relative paths and updated their dependent metadata hashes plus the Stage 9 manifest's Stage 7 reference. [release_path_redaction.json](release_path_redaction.json) records original and public checksums, and the original freeze ID remains a historical label. **No weights, rankings, qrels, experiment parameters, or metric tables changed.** `verify_freeze(check_raw=False)` succeeded against the public metadata and the local pinned weights after redaction. The unredacted byte-for-byte freeze can be identified by the ledger's original hashes; this metadata migration must not be interpreted as a new pre-test freeze.

`.gitattributes` preserves `data/`, `reports/`, and `notebooks/` byte-for-byte. This matters because several frozen CSV/JSON artifacts use CRLF and their published checksums must survive checkout on a different operating system. The demo corpus builder explicitly writes CRLF on every platform; its Git index bytes were verified equal to the working file and to the documented SHA-256.

## Verification

| Check | Local result |
| --- | --- |
| Full pytest suite, including API integration and real-browser UI end-to-end | **110 passed**, 1 upstream Starlette/httpx deprecation warning; 50.96 s |
| Ruff format + selected E/F/I lint over serving, UI tests, release scripts and CI-targeted modules | **19 files checked; all checks passed** |
| Browser UI | Chrome headless: LaTeX preview and rendered hits, 5 top-K results, two-method comparison, real timings; no page errors |
| CPU Docker build | **Succeeded** as `mathrank:1.0.0`; image size **158,656,402 bytes** (~151.3 MiB) |
| Clean-container smoke | `/ready`, `/`, `/static/app.js`, local KaTeX, `/version` all HTTP 200; `POST /search` returned 3 real Math BM25 hits, top result `demo-alg-003` |
| Release corpus determinism | 48 unique attributed prompts; generator reproduced byte-identical `problems_v1.jsonl` |
| Path and exclusion audit | No machine-local absolute path strings found in tracked source/document/report paths after redaction; `.gitignore` excludes raw data, checkpoints, indexes, caches, temporary files, local env files and the upstream PDF |
| GitHub Actions | Workflow updated for formatting/lint, unit/API/browser tests, Docker build and smoke; **not run on GitHub in this workspace** |

The local Python test host used Python 3.13 on Windows; the production container uses the pinned Python 3.11-slim base. The one warning is from the installed FastAPI/Starlette test client compatibility path and did not fail a test. Local tests do not establish that the GitHub-hosted workflow has passed.

## Release load test on 48 prompts

The local HTTP test sent 40 requests for each method/concurrency setting; all **240/240** succeeded. It used the release config and wrote [load_test_release.csv](load_test_release.csv), keeping Stage 10's 24-prompt load results separate. P50/P95 and throughput are client-observed and machine-specific. The test corpus is not a relevance benchmark.

| Method | Concurrent requests | P50 | P95 | Throughput | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math BM25 | 1 | 3.33 ms | 4.11 ms | 291.71 q/s | 0/40 |
| Math BM25 | 4 | 9.88 ms | 14.46 ms | 385.90 q/s | 0/40 |
| Math BM25 | 8 | 17.98 ms | 28.39 ms | 385.67 q/s | 0/40 |
| Symbolic | 1 | 3.33 ms | 10.96 ms | 195.35 q/s | 0/40 |
| Symbolic | 4 | 12.23 ms | 21.14 ms | 288.31 q/s | 0/40 |
| Symbolic | 8 | 23.72 ms | 32.61 ms | 302.47 q/s | 0/40 |

Combined cold index-build + first-ready time was **2.11 s**, warm service start **1.98 s**, and observed peak service RSS **120.67 MiB** in this run. These figures are not directly comparable with the Stage 9 full-corpus benchmark or the Stage 10 24-prompt measurements because corpus, environment and run conditions differ. Optional E5/Hybrid modes were not loaded in this CPU release test; Stage 10's experimental-mode measurements remain historical.

## Remaining limits and release state

- The service method was chosen after the official benchmark; no fresh independent qrel set validates that choice. The demo corpus has no qrels. No SOTA or user-adoption claim is made.
- Official MathNet-Retrieve qrels may be incomplete or imperfect; three trained E5 variants used one seed. Hard-negative and hybrid negative results remain visible.
- BGE-M3 and Qwen3 were research baselines, not default serving methods. Frozen E5 and Hybrid require externally supplied pinned weights/checkpoints and extra dependencies; the CPU container intentionally omits them.
- Upstream datasets and model weights are excluded from Git. Historical reports contain short attributed upstream problem excerpts under the dataset's own terms; individual upstream source rights should be reviewed before external redistribution.
- Automatic approval review rejected deletion of the local ignored `tmp/` directory used to unpack KaTeX, with the reason reported only as “blocked by policy.” That directory is excluded from Git and Docker; it is not part of the release payload.
- Git was initialized locally and the release payload committed. This report does not claim that GitHub-hosted CI passed; check the [workflow history](https://github.com/AndHunter/MathRank/actions) for the published revision.

## Launch

```bash
python -m pip install -e ".[serve]"
python scripts/build_index.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8000/`. Alternatively use `docker compose up --build -d`. The [deployment guide](../docs/deployment.md) describes the optional methods and production limits. These checks establish **local validation**. The [release page](https://github.com/AndHunter/MathRank/releases/tag/v1.0.0) and GitHub Actions history provide the publication and remote CI record.
