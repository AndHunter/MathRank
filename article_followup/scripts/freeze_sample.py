"""Freeze a label-blind random query sample before diagnostic inspection."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup"
SOURCE = ROOT / "data/raw/mathnet_retrieve/easy/queries.jsonl"
SEED = 20261229


def main() -> None:
    target = OUT / "sample_ids.json"
    if target.exists():
        raise FileExistsError("Sample already frozen; refusing to replace it")
    rows = [
        json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()
    ]
    ids = sorted(str(row["_id"]) for row in rows)
    if len(ids) != 15000 or len(set(ids)) != 15000:
        raise ValueError("Unexpected official query IDs")
    sample = sorted(random.Random(SEED).sample(ids, 100))
    if len(set(sample)) != 100:
        raise AssertionError("Sample contains duplicate query IDs")
    target.write_text(
        json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plan = {
        "seed": SEED,
        "method": "random.Random(seed).sample(sorted(all 15000 official query IDs), 100); sort selected IDs for storage",
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "sample_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "count": 100,
        "labels_or_rankings_read": False,
    }
    (OUT / "sampling_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(plan["sample_sha256"])


if __name__ == "__main__":
    main()
