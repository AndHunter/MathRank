"""Record final stage-8 code, report, notebook, and dependency checksums."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ranking.workflow import sha256


def main():
    target = ROOT / "reports/hybrid_manifest.json"
    manifest = json.loads(target.read_text(encoding="utf-8"))
    files = [
        "configs/ranking.yaml",
        "src/retrieval/fusion.py",
        "src/retrieval/hybrid.py",
        "src/features/ranking_features.py",
        "src/ranking/catboost_ranker.py",
        "src/ranking/symbolic_confidence.py",
        "src/ranking/workflow.py",
        "scripts/build_ranking_dataset.py",
        "scripts/train_ranker.py",
        "scripts/run_hybrid_experiments.py",
        "scripts/measure_hybrid_artifacts.py",
        "scripts/build_hybrid_notebook.py",
        "scripts/finalize_hybrid_manifest.py",
        "docs/hybrid_protocol.md",
        "reports/hybrid_report.md",
        "reports/hybrid_sizes.json",
        "reports/stage8_real_review.csv",
        "notebooks/07_hybrid_ranking.ipynb",
        "tests/test_hybrid_ranking.py",
        "tests/test_hybrid_artifacts.py",
        "pyproject.toml",
        "README.md",
    ]
    manifest["final_artifacts_sha256"] = {name: sha256(ROOT / name) for name in files}
    manifest["dependency_versions"] = {
        name: version(name)
        for name in (
            "numpy",
            "pandas",
            "pyarrow",
            "scikit-learn",
            "sympy",
            "catboost",
            "torch",
            "transformers",
            "faiss-cpu",
        )
    }
    manifest["python_version"] = sys.version
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"finalized {target}")


if __name__ == "__main__":
    main()
