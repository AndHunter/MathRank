# Reproducing MathRank

## Two reproducibility targets

The public CPU service and its small offline smoke experiment run from a fresh clone without the excluded research data. The **historical Stage 9 official experiment** is frozen at tag `v1.0.0`: all 21 source-file SHA-256 values in `reports/final_experiment_manifest.json` match that tag. Later formatting changes 17 of those byte hashes, so use the tag for exact historical code and do not rewrite the frozen manifest. Source data, model weights, intermediate rankings and indexes are excluded from Git and must be obtained or rebuilt separately. A clean clone alone cannot reproduce the old final scores.

## Clean service setup

Use Python 3.11 or newer. From the repository root on Linux/macOS:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[serve,test,lint,research]'
python scripts/reproduce.py smoke
python scripts/reproduce.py service
python -m pytest -q tests --ignore=tests/e2e
ruff format --check .
ruff check .
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

On Windows PowerShell, replace activation with `.venv\Scripts\Activate.ps1`; use `python -m pip install -e ".[serve,test,lint,research]"`; run the subsequent commands unchanged. For the service alone, `.[serve]` is sufficient. `docker compose up --build -d` is an alternative CPU service path. The default profile uses only the 48 original CC0 demo prompts in `data/demo/problems_v1.jsonl`, never official qrels.

## Research stages and prerequisites

`scripts/reproduce.py STAGE [--dry-run]` prints and runs the named sequence, using the active Python and `PYTHONHASHSEED=0`. Run `--dry-run` first. The script does not silently download models for the service or run the sealed official benchmark. Install `.[research]` for data/classical/symbolic work; add `.[dense]` for frozen vector inference, `.[training]` for fine-tuning, and `.[ranking]` for CatBoost. These groups are convenient version ranges, **not an exact lock**; `requirements-serving.lock` pins the CPU serving environment. Exact historical package versions, hardware and model revisions are recorded in the per-stage manifests and Stage 9 freeze. Research users should create an environment from those recorded versions if byte-level replication matters.

| Stage | Command | Inputs / practical budget |
| --- | --- | --- |
| Offline smoke | `python scripts/reproduce.py smoke` | Three original documents; seconds, CPU only. |
| Source audit and preparation | `python scripts/reproduce.py data` | Pinned MathNet and MathNet-Retrieve downloads from `data/manifest.json`; network, several GB free disk and RAM for Parquet. |
| Classical | `python scripts/reproduce.py classical` | Prepared independent dev data; CPU, minutes. |
| Dense | `python scripts/reproduce.py dense` | Research extras and pinned external model revisions in `configs/dense.yaml`; multiple GB model cache and RAM, GPU optional. |
| Symbolic | `python scripts/reproduce.py symbolic` | Prepared dev data; CPU, potentially long parser run. |
| Mining | `python scripts/reproduce.py mining` | Prepared independent training pool and verified labels; CPU and disk. |
| Fine-tuning | `python scripts/reproduce.py finetuning` | Pinned E5 weights and training artifacts; GPU/Intel Arc A380 recommended, hours. |
| Hybrid | `python scripts/reproduce.py hybrid` | Trained encoders/ranker inputs; CatBoost and substantial RAM/disk. |
| Service | `python scripts/reproduce.py service` | Bundled 48-prompt demo; CPU, seconds. |
| Historical official | `python scripts/reproduce.py official --allow-official` | **Only on `v1.0.0` with all pinned raw files and weights.** Multi-hour run; never for iterative model selection. |

Budgets are order-of-magnitude planning estimates, not measured promises. The 117,088-document final benchmark reported peak RSS, VRAM, latency and index sizes per system in `reports/final_report.md`; check that table before provisioning hardware. Dense model caches and weights are not redistributed. Pinned upstream revisions and file SHA-256 values are in `data/manifest.json`, `configs/dense.yaml`, `reports/dense_manifest.json`, and `reports/final_experiment_manifest.json`. Stage 9's manifest also binds encoder and ranker weight hashes, the frozen candidate pool and dependency versions.

## Verification boundaries

`python scripts/download_data.py` validates upstream file checksums and will fail on a changed or unavailable revision. The official command requires raw data and artifacts that are not in Git; the public clone was checked for service/test reproducibility only. Historical figures can be regenerated from published CSVs with `python scripts/build_release_figures.py`, but that verifies plotting, not model inference or labels. The frozen official test must not be used for further tuning. The new independent benchmark proposed for Stage 12 has no expert-confirmed labels yet; no new model training or quality claim follows from it.
