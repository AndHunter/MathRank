"""Check every published 100-query text-free ranking list in a clean clone."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads(
        (OUT / "public_sample_manifest.json").read_text(encoding="utf-8")
    )
    sample = set(
        json.loads(
            (ROOT / "article_followup/sample_ids.json").read_text(encoding="utf-8")
        )
    )
    canonical = hashlib.sha256(
        json.dumps(sorted(sample), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if len(sample) != 100 or canonical != manifest["sample_ids_canonical_sha256"]:
        raise ValueError("Published sample IDs changed")
    if len(manifest["files"]) != 17:
        raise ValueError("Expected 15 systems, one pool and one top-200")
    total = 0
    for item in manifest["files"]:
        path = OUT / item["path"]
        if sha(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Sample file checksum differs: {item['system']}")
        frame = pd.read_parquet(path)
        if list(frame.columns) != ["query_id", "doc_id", "rank", "score"]:
            raise ValueError(f"Unexpected ranking schema: {item['system']}")
        if len(frame) != item["rows"] or set(frame.query_id) != sample:
            raise ValueError(f"Incomplete sample: {item['system']}")
        for _, group in frame.groupby("query_id", sort=False):
            if group.doc_id.nunique() != len(group) or group["rank"].tolist() != list(
                range(1, len(group) + 1)
            ):
                raise ValueError(f"Duplicate document or rank: {item['system']}")
        total += len(frame)
    print(json.dumps({"systems_and_pools": 17, "queries": 100, "rows": total}))


if __name__ == "__main__":
    main()
