"""Pin Stage 15 input, code and result hashes after all dev checks complete."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "configs/logic_multisource.yaml",
    "scripts/prepare_logic_multisource.py",
    "scripts/probe_logic_sources.py",
    "scripts/label_logic_multisource.py",
    "scripts/run_logic_multisource.py",
    "scripts/build_logic_multisource_notebook.py",
    "scripts/finalize_logic_multisource.py",
    "src/logic/strong_index.py",
    "data/logic_real/test_seal.json",
    "data/logic_multisource/unseen_source_test_seal.json",
    "data/logic_multisource/manifest.json",
    "data/logic_multisource/native_qrels_manifest.json",
    "data/logic_multisource/native_qrels.parquet",
    "data/logic_multisource/ranking_manifest.json",
    "data/logic_multisource/ranking_per_query.parquet",
    "reports/logic/multisource_source_probe.csv",
    "reports/logic/multisource_lra_probe.csv",
    "reports/logic/ranking_results.csv",
    "reports/logic/sequential_timing_diagnostic.csv",
    "reports/logic/ablation_results.csv",
    "reports/logic/paired_intervals.csv",
    "reports/logic/figures/stage15_positive_queries.png",
    "reports/logic/figures/stage15_solver_cost.png",
    "reports/logic/figures/stage15_ranking_curves.png",
    "reports/logic/figures/stage15_symbolic_ablation.png",
    "reports/logic/figures/stage15_family_results.png",
    "notebooks/11_budget_aware_ranking.ipynb",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finalize() -> dict:
    paths = {name: sha256(ROOT / name) for name in FILES}
    label = json.loads(
        (ROOT / "data/logic_multisource/native_qrels_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    source = json.loads(
        (ROOT / "data/logic_multisource/manifest.json").read_text(encoding="utf-8")
    )
    if label["qrels_sha256"] != paths["data/logic_multisource/native_qrels.parquet"]:
        raise ValueError("Label checksum mismatch")
    if (
        source["new_test_seal_sha256"]
        != paths["data/logic_multisource/unseen_source_test_seal.json"]
    ):
        raise ValueError("New sealed source checksum mismatch")
    packages = {}
    for package in (
        "z3-solver",
        "zstandard",
        "pandas",
        "pyarrow",
        "numpy",
        "scipy",
        "scikit-learn",
        "psutil",
        "nbformat",
        "nbclient",
        "ruff",
        "pytest",
    ):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    result = {
        "purpose": "Stage 15 development run only; both sealed tests remain unopened",
        "input_archive_sha256": {
            "QF_LIA": source["qf_lia_archive_sha256"],
            "QF_LRA": source["qf_lra_archive_sha256"],
        },
        "files_sha256": paths,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
            "packages": packages,
        },
    }
    path = ROOT / "data/logic_multisource/artifacts_manifest.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


if __name__ == "__main__":
    output = finalize()
    print("pinned", len(output["files_sha256"]), "artifacts")
