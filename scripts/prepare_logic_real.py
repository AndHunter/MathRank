"""Create a licensed, source-family-split SMT-LIB pilot without opening test labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.logic.real_data import parse_source, stream_selected


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_lf(path: Path, payload: dict) -> None:
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def prepare(config_path: Path, output: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    family_split = {
        name: split
        for split, names in config["split_origin_families"].items()
        for name in names
    }
    if sum(map(len, config["split_origin_families"].values())) != len(family_split):
        raise ValueError("An origin family appears in multiple splits")
    selected = set(config["selected_source_families"])
    rows = []
    rejection = Counter()
    seen_by_family = defaultdict(int)
    archives = {}
    for logic, archive_name in config["archives"].items():
        archive = ROOT / archive_name
        if not archive.exists():
            raise FileNotFoundError(f"Download {logic} from {config['source_record']}")
        archives[logic] = {"path": archive_name, "sha256": file_hash(archive)}
        for path, data in stream_selected(archive, selected, config["max_bytes"]):
            family = "/".join(path.split("/")[2:4])
            if seen_by_family[family] >= config["max_per_source_family"]:
                continue
            seen_by_family[family] += 1
            origin = (
                family.split("/", 1)[1].split("-PT-")[0]
                if family.startswith("20220307-SMPT/")
                else family.split("/", 1)[0]
            )
            split = family_split.get(origin)
            if split is None:
                rejection["unallocated_family"] += 1
                continue
            row = parse_source(
                path,
                data,
                source_record=config["source_record"],
                timeout_ms=config["validation_timeout_ms"],
                check=split != "test",
            )
            if row is None:
                rejection["licence_status_parse_or_validation"] += 1
                continue
            row["split"] = split
            rows.append(row)
    priority = {"test": 0, "dev": 1, "train": 2}
    rows.sort(key=lambda x: (priority[x["split"]], x["source_path"]))
    unique = {}
    for row in rows:
        key = row["normalized_hash"]
        if key in unique:
            rejection["normalized_duplicate"] += 1
            continue
        unique[key] = row
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(unique.values()).sort_values(["split", "source_path"])
    if frame.empty or not {"dev", "test"}.issubset(set(frame["split"])):
        raise ValueError("No eligible dev and test formulas")
    if any(frame.groupby("origin_family")["split"].nunique() > 1):
        raise AssertionError("Origin-family leakage")
    frame.to_parquet(output / "formulas.parquet", index=False)
    test = frame[frame.split == "test"]
    seal = {
        "purpose": "Stage 14 sealed test: no pair labels or model selection",
        "config_sha256": file_hash(config_path),
        "formulas": test[["formula_id", "source_sha256", "origin_family"]].to_dict(
            "records"
        ),
    }
    write_json_lf(output / "test_seal.json", seal)
    manifest = {
        "source_record": config["source_record"],
        "archives": archives,
        "config_sha256": file_hash(config_path),
        "counts_by_split": frame.groupby("split").size().to_dict(),
        "counts_by_logic": frame.groupby("logic").size().to_dict(),
        "origin_families_by_split": frame.groupby("split")["origin_family"]
        .nunique()
        .to_dict(),
        "rejections": dict(rejection),
        "test_seal_sha256": file_hash(output / "test_seal.json"),
    }
    write_json_lf(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/logic_real.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "data/logic_real")
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.output), indent=2))
