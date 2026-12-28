"""Record immutable Stage 10 input and output checksums after validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.serving.config import ROOT, load_settings  # noqa: E402
from src.serving.indexing import (  # noqa: E402
    index_folder,
    load_corpus,
    load_index,
    sha256_file,
)

FILES = (
    "configs/production.yaml",
    "data/demo/problems.jsonl",
    "data/demo/README.md",
    "requirements-serving.lock",
    "Dockerfile",
    "docker-compose.yaml",
    ".dockerignore",
    ".github/workflows/ci.yml",
    "scripts/build_index.py",
    "scripts/load_test.py",
    "scripts/finalize_production.py",
    "src/api/main.py",
    "src/api/schemas.py",
    "src/api/dependencies.py",
    "src/serving/config.py",
    "src/serving/indexing.py",
    "src/serving/runtime.py",
    "src/serving/monitoring.py",
    "reports/load_test_results.csv",
    "reports/load_test_cpu_results.csv",
    "reports/production_report.md",
)


def main() -> None:
    settings = load_settings()
    docs, _, corpus_sha = load_corpus(settings)
    indexes = {}
    for method in ("math_bm25", "symbolic"):
        loaded = load_index(settings, method, docs, corpus_sha)
        folder = index_folder(settings, method, corpus_sha)
        indexes[method] = {
            "version": loaded.manifest["version"],
            "manifest_sha256": sha256_file(folder / "manifest.json"),
            "files_sha256": loaded.manifest["files_sha256"],
        }
    image = None
    try:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}|{{.Size}}",
                "mathrank:stage10",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        identifier, size = result.stdout.strip().split("|", 1)
        image = {"tag": "mathrank:stage10", "id": identifier, "bytes": int(size)}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    output = {
        "application_version": settings.values["application"]["version"],
        "python_hash_seed": os.environ["PYTHONHASHSEED"],
        "corpus_sha256": corpus_sha,
        "documents": len(docs),
        "indexes": indexes,
        "docker_image": image,
        "files_sha256": {name: sha256_file(ROOT / name) for name in FILES},
    }
    target = ROOT / "reports/production_manifest.json"
    target.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(target)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "0"
        raise SystemExit(subprocess.call([sys.executable, *sys.argv], env=environment))
    main()
