"""Read-only verification of the committed MathRank Logic audit artifacts.

Ignored source archives and pair-level Parquet are checked when present locally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or altered artifact: {path.relative_to(ROOT)}")


def verify() -> dict:
    config_path = ROOT / "configs/logic_final.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report = ROOT / "reports/logic"
    data = ROOT / "data/logic_final"
    smpt = json.loads((data / "smpt_label_manifest.json").read_text(encoding="utf-8"))
    dartagnan = json.loads(
        (data / "dartagnan_label_manifest.json").read_text(encoding="utf-8")
    )
    result = json.loads(
        (report / "final_smpt_manifest.json").read_text(encoding="utf-8")
    )
    verify_hash(
        ROOT / "data/logic_real/test_seal.json", config["stage14_test_seal_sha256"]
    )
    verify_hash(
        ROOT / "data/logic_multisource/unseen_source_test_seal.json",
        config["stage15_dartagnan_seal_sha256"],
    )
    verify_hash(config_path, result["frozen_config_sha256"])
    verify_hash(report / "final_smpt_validation.csv", smpt["validation_sha256"])
    verify_hash(
        report / "final_dartagnan_validation.csv", dartagnan["validation_sha256"]
    )
    verify_hash(report / "final_smpt_results.csv", result["results_sha256"])
    if not smpt["complete"] or smpt["checked_pairs"] != 12210:
        raise ValueError("Committed SMPT labelling manifest is incomplete")
    if dartagnan["eligible_for_metrics"] or dartagnan["eligible_formulas"] != 0:
        raise ValueError("Dartagnan is incorrectly marked evaluable")
    results = pd.read_csv(report / "final_smpt_results.csv")
    if len(results) != 30 or set(results.queries) != {101}:
        raise ValueError("Sealed aggregate result rows are incomplete")
    timings = pd.read_csv(report / "timing_repeats.csv")
    expected_methods = {
        "BM25",
        "BM25 + cost proxy",
        "Symbolic v14",
        "Strong symbolic",
    }
    if (
        len(timings) != 400
        or set(timings.method) != expected_methods
        or timings.duplicated(["repetition", "method", "budget_ms"]).any()
        or timings.groupby("method").repetition.nunique().to_dict()
        != dict.fromkeys(expected_methods, 20)
    ):
        raise ValueError("Twenty-run dev timing table is incomplete")
    real_manifest = json.loads(
        (ROOT / "data/logic_real/manifest.json").read_text(encoding="utf-8")
    )
    optional = {
        "source_qf_lia": (
            ROOT / real_manifest["archives"]["QF_LIA"]["path"],
            real_manifest["archives"]["QF_LIA"]["sha256"],
        ),
        "source_qf_lra": (
            ROOT / real_manifest["archives"]["QF_LRA"]["path"],
            real_manifest["archives"]["QF_LRA"]["sha256"],
        ),
        "smpt_qrels": (data / "smpt_qrels.parquet", smpt["qrels_sha256"]),
        "smpt_per_query": (
            data / "smpt_per_query.parquet",
            result["per_query_sha256"],
        ),
    }
    present = []
    for label, (path, expected) in optional.items():
        if path.exists():
            verify_hash(path, expected)
            present.append(label)
    return {
        "protocol_commit": result["protocol_commit"],
        "sealed_smpt_pairs": smpt["checked_pairs"],
        "sealed_positive_queries": result["evaluated_queries"],
        "dartagnan_evaluable": dartagnan["eligible_for_metrics"],
        "dev_timing_repetitions": int(timings.repetition.nunique()),
        "optional_local_artifacts_verified": present,
        "status": "verified",
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
