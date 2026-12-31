"""Copy the verified text-free hybrid per-query table into the public package."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "article_followup/cache/hybrid_per_query.parquet"
TARGET = ROOT / "article_followup/final_audit/hybrid_per_query.parquet"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads(
        (ROOT / "article_followup/diagnostics_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if sha(SOURCE) != manifest["cache_per_query_sha256"]:
        raise ValueError("Posthoc per-query cache differs from verified diagnostics")
    if TARGET.exists():
        raise FileExistsError("Public per-query table already exists")
    frame = pd.read_parquet(SOURCE)
    expected = {
        "query_id",
        "tier",
        "variant",
        "gold_rank",
        "gold_in_union",
        "gold_in_pool200",
        "union_size",
        "pool_size",
        "latency_ms",
    }
    if set(frame.columns) != expected or len(frame) != 450000:
        raise ValueError("Unexpected per-query schema/size")
    if frame.groupby(["tier", "variant"]).query_id.nunique().ne(15000).any():
        raise ValueError("Missing or duplicate query ID")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, TARGET)
    if sha(TARGET) != sha(SOURCE):
        raise ValueError("Public per-query copy checksum mismatch")
    print(
        json.dumps(
            {"rows": len(frame), "bytes": TARGET.stat().st_size, "sha256": sha(TARGET)}
        )
    )


if __name__ == "__main__":
    main()
