"""One-time portable-path redaction of Stage 7 metadata and dependent hashes.

This changes only local path strings and metadata checksums, never weights,
rankings, qrels, result tables, or experiment parameters. The original freeze
label is retained as historical provenance and recorded in the ledger.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LEDGER = REPORTS / "release_path_redaction.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def portable(value: str) -> str:
    if not value:
        return value
    path = PureWindowsPath(value)
    if not path.is_absolute():
        return value.replace("\\", "/")
    pieces = path.parts
    try:
        start = next(index for index, part in enumerate(pieces) if part == "data")
    except StopIteration as exc:
        raise ValueError(
            f"Unexpected absolute path in research metadata: {value}"
        ) from exc
    relative = Path(*pieces[start:]).as_posix()
    if not relative.startswith("data/checkpoints/stage7/"):
        raise ValueError(f"Unexpected checkpoint path in research metadata: {value}")
    return relative


def main() -> None:
    if LEDGER.exists():
        raise ValueError(
            "Release redaction already recorded; do not rewrite the audit ledger"
        )
    runs = [
        REPORTS / "training_runs" / f"{name}_seed20261225.json"
        for name in ("A_random", "B_hard", "C_mixed")
    ]
    train = REPORTS / "finetuning_train_manifest.json"
    stage7 = REPORTS / "finetuning_manifest.json"
    freeze = REPORTS / "final_experiment_manifest.json"
    files = [*runs, train, stage7, freeze]
    before = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in files
    }
    original = read(freeze)
    if before["reports/finetuning_manifest.json"] != original["stage7_manifest_sha256"]:
        raise ValueError("Original frozen Stage 7 checksum does not match")
    for path in runs:
        data = read(path)
        data["export_path"] = portable(data["export_path"])
        write(path, data)
    training = read(train)
    for item in training["summaries"]:
        item["export_path"] = portable(item["export_path"])
    for path in runs:
        key = str(path.relative_to(ROOT)).replace("/", "\\")
        training["logs"][key] = sha(path)
    write(train, training)
    stage7_data = read(stage7)
    stage7_data["train_manifest_sha256"] = sha(train)
    for item in stage7_data["models"]:
        item["local_path"] = portable(item["local_path"])
    write(stage7, stage7_data)
    frozen = read(freeze)
    frozen["stage7_manifest_sha256"] = sha(stage7)
    write(freeze, frozen)
    after = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in files
    }
    write(
        LEDGER,
        {
            "purpose": "Redact machine-local absolute checkpoint paths for public release",
            "original_freeze_id": original["freeze_id"],
            "freeze_id_note": "Historical pre-test label retained; public metadata bytes differ only by portable path redaction and dependent hashes",
            "before_sha256": before,
            "after_sha256": after,
            "unchanged_research_payloads": [
                "reports/final_results.csv",
                "reports/final_ablation.csv",
                "reports/final_metrics_manifest.json",
            ],
        },
    )


if __name__ == "__main__":
    main()
