"""Count QF_LIA/QF_LRA licence and size constraints without test labels."""

from __future__ import annotations

import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
import zstandard

from src.logic.real_data import LICENSE, STATUS


def audit(archive: Path, max_bytes: int) -> dict:
    counts = Counter()
    families = Counter()
    with archive.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".smt2"):
                        continue
                    counts["files"] += 1
                    if member.size <= max_bytes:
                        counts["under_size_cap"] += 1
                    if member.size > 500_000:
                        continue
                    source = tar.extractfile(member)
                    if source is None:
                        continue
                    text = source.read().decode("utf-8", errors="replace")
                    licence = LICENSE.search(text)
                    if not licence:
                        continue
                    counts["explicit_licence_under_500k"] += 1
                    if member.size > max_bytes:
                        continue
                    counts["explicit_licence_under_size_cap"] += 1
                    if (status := STATUS.search(text)) and status.group(1) == "sat":
                        counts["licensed_sat_under_size_cap"] += 1
                        family = "/".join(member.name.split("/")[2:4])
                        families[family] += 1
    return {"counts": dict(counts), "licensed_sat_families": dict(families)}


if __name__ == "__main__":
    config = yaml.safe_load(
        (ROOT / "configs/logic_real.yaml").read_text(encoding="utf-8")
    )
    results = {
        logic: audit(ROOT / path, config["max_bytes"])
        for logic, path in config["archives"].items()
    }
    destination = ROOT / "reports/logic/real_data_audit.json"
    destination.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    print(
        json.dumps(
            {logic: result["counts"] for logic, result in results.items()}, indent=2
        )
    )
