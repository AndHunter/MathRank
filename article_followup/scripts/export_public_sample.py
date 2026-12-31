"""Publish the frozen 100-query ID/score sample without source problem text."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit/public_sample_rankings"
SOURCE = ROOT / "article_followup/final_audit/rankings"
MANIFEST = ROOT / "article_followup/final_audit/public_sample_manifest.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sample_path = ROOT / "article_followup/sample_ids.json"
    sample = set(json.loads(sample_path.read_text(encoding="utf-8")))
    if len(sample) != 100:
        raise ValueError("Frozen random sample changed")
    plan = json.loads(
        (ROOT / "article_followup/sampling_plan.json").read_text(encoding="utf-8")
    )
    raw_sample = sample_path.read_bytes()
    lf_sample = raw_sample.replace(b"\r\n", b"\n")
    if plan["sample_sha256"] not in {
        hashlib.sha256(version).hexdigest()
        for version in (raw_sample, lf_sample, lf_sample.replace(b"\n", b"\r\n"))
    }:
        raise ValueError("Frozen sample checksum mismatch")
    full_manifest = json.loads(
        (ROOT / "article_followup/final_audit/rankings_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for item in full_manifest["files"]:
        name = item["system"]
        source = SOURCE / f"{name}.parquet"
        if sha(source) != item["sha256"]:
            raise ValueError(f"Full export checksum mismatch: {name}")
        parts = []
        reader = pq.ParquetFile(source)
        for batch in reader.iter_batches(batch_size=20000):
            frame = batch.to_pandas()
            selected = frame[frame.query_id.isin(sample)]
            if not selected.empty:
                parts.append(selected)
        frame = pd.concat(parts, ignore_index=True)
        if frame.query_id.nunique() != 100 or set(frame.query_id) != sample:
            raise ValueError(f"Sample query IDs missing in {name}")
        if (
            frame.groupby("query_id")
            .apply(
                lambda part: part["rank"].tolist() == list(range(1, len(part) + 1)),
                include_groups=False,
            )
            .eq(False)
            .any()
        ):
            raise ValueError(f"Sample ranks conflict in {name}")
        target = OUT / f"{name}.parquet"
        frame.to_parquet(target, index=False, compression="zstd")
        files.append(
            {
                "system": name,
                "path": f"public_sample_rankings/{name}.parquet",
                "bytes": target.stat().st_size,
                "sha256": sha(target),
                "queries": 100,
                "rows": len(frame),
                "full_export_sha256": item["sha256"],
            }
        )
        print(f"sampled {name}: {len(frame)} rows", flush=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "status": "frozen_100_query_posthoc_sample_not_full_metrics",
                "sample_ids_original_sha256": plan["sample_sha256"],
                "sample_ids_canonical_sha256": hashlib.sha256(
                    json.dumps(sorted(sample), ensure_ascii=False).encode("utf-8")
                ).hexdigest(),
                "benchmark_revision": full_manifest["benchmark_revision"],
                "schema": full_manifest["schema"],
                "license_and_attribution": full_manifest["attribution"],
                "files": files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"public sample total bytes: {sum(item['bytes'] for item in files)}")


if __name__ == "__main__":
    main()
