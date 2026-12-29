"""Audit independent SMT-LIB generators and seal an unseen-source benchmark.

No solver is run on the sealed source. The raw archive and formulas stay ignored.
Only file-level CC BY 4.0 licences are accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
import zstandard

from src.logic.real_data import LICENSE, LOGIC, STATUS

LICENCE = "https://creativecommons.org/licenses/by/4.0"
DECLARATION = re.compile(
    rb"\(declare-(?:fun\s+([^\s\)]+)\s+\(\)|const\s+([^\s\)]+))\s+(Int|Real|Bool)\s*\)"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_archive(
    path: Path, max_bytes: int, sources: set[str]
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    audit: dict[str, Counter] = defaultdict(Counter)
    with path.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".smt2"):
                        continue
                    parts = member.name.split("/")
                    if len(parts) < 4 or parts[2] not in sources:
                        continue
                    source = parts[2]
                    audit[source]["files"] += 1
                    if member.size > max_bytes:
                        audit[source]["over_size"] += 1
                        continue
                    content = archive.extractfile(member)
                    if content is None:
                        continue
                    body = content.read()
                    text = body.decode("utf-8", errors="replace")
                    licence = LICENSE.search(text)
                    if not licence or licence.group(1).rstrip("/") != LICENCE:
                        audit[source]["no_file_licence"] += 1
                        continue
                    logic = LOGIC.search(text)
                    status = STATUS.search(text)
                    if not logic or not status or status.group(1) != "sat":
                        audit[source]["not_sat_header"] += 1
                        continue
                    if (
                        text.count("(check-sat") != 1
                        or "(push" in text
                        or "(pop" in text
                    ):
                        audit[source]["not_single_check"] += 1
                        continue
                    declarations = tuple(
                        sorted(
                            ((a or b).decode("utf-8", errors="replace"), sort.decode())
                            for a, b, sort in DECLARATION.findall(body)
                        )
                    )
                    records.append(
                        {
                            "source_generator": source,
                            "source_path": member.name,
                            "source_sha256": sha256(body),
                            "licence": licence.group(1),
                            "licence_basis": "file_set_info",
                            "logic": logic.group(1),
                            "source_status": status.group(1),
                            "bytes": member.size,
                            "declaration_count": len(declarations),
                            "declaration_signature_sha256": sha256(
                                repr(declarations).encode()
                            ),
                            "assertion_count_textual": len(
                                re.findall(rb"\(assert\s", body)
                            ),
                            "original_formula": text,
                        }
                    )
                    audit[source]["eligible_header"] += 1
    return records, {name: dict(counts) for name, counts in sorted(audit.items())}


def prepare(config_path: Path, output: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    old_seal = ROOT / "data/logic_real/test_seal.json"
    old_hash = file_sha256(old_seal)
    if old_hash != config["stage14_test_seal_sha256"]:
        raise ValueError("Stage 14 sealed test checksum changed")
    sources = set(config["source_limits"]) | {config["sealed_source"]}
    records, audit = scan_archive(
        ROOT / config["qf_lia_archive"], config["max_source_bytes"], sources
    )
    lra_records, lra_audit = scan_archive(
        ROOT / config["qf_lra_archive"],
        config["max_source_bytes"],
        {"2017-Heizmann-UltimateInvariantSynthesis", "2019-ezsmt"},
    )
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        by_source[row["source_generator"]].append(row)
    for values in by_source.values():
        values.sort(key=lambda row: (row["bytes"], row["source_path"]))
    selected = []
    for source, limit in config["source_limits"].items():
        if len(by_source[source]) < limit:
            raise ValueError(f"Insufficient licensed files from {source}")
        selected.extend(by_source[source][:limit])
    sealed = by_source[config["sealed_source"]]
    if not sealed:
        raise ValueError("No eligible unseen-source files to seal")
    output.mkdir(parents=True, exist_ok=True)
    sealed_manifest = {
        "purpose": "Stage 15 unopened source-held-out benchmark; no labels or model selection",
        "source_generator": config["sealed_source"],
        "source_record": config["source_record"],
        "archive_sha256": file_sha256(ROOT / config["qf_lia_archive"]),
        "selection": "all explicitly CC BY 4.0, SAT-header, single-check files <= max_source_bytes; metadata only",
        "config_sha256": file_sha256(config_path),
        "stage14_test_seal_sha256": old_hash,
        "formulas": [
            {
                key: row[key]
                for key in ("source_path", "source_sha256", "licence", "logic", "bytes")
            }
            for row in sealed
        ],
    }
    seal_path = output / "unseen_source_test_seal.json"
    seal_path.write_text(
        json.dumps(sealed_manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    pd.DataFrame(selected).to_parquet(
        output / "external_dev_sources.parquet", index=False
    )
    pd.DataFrame(lra_records).to_parquet(
        output / "external_lra_candidates.parquet", index=False
    )
    manifest = {
        "source_record": config["source_record"],
        "qf_lia_archive_sha256": sealed_manifest["archive_sha256"],
        "qf_lra_archive_sha256": file_sha256(ROOT / config["qf_lra_archive"]),
        "stage14_test_seal_sha256": old_hash,
        "new_test_seal_sha256": file_sha256(seal_path),
        "selected_dev_by_generator": dict(
            Counter(row["source_generator"] for row in selected)
        ),
        "sealed_generator": config["sealed_source"],
        "sealed_count": len(sealed),
        "audit": audit,
        "qf_lra_audit": lra_audit,
        "qf_lra_sat_header_candidates": len(lra_records),
        "selection_limitations": (
            "Headers and explicit licences are audited. Cross-file semantic variable "
            "identity and natural implication relations are not assumed."
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/logic_multisource.yaml"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/logic_multisource")
    arguments = parser.parse_args()
    print(json.dumps(prepare(arguments.config, arguments.output), indent=2))
