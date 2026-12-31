"""Export frozen text-free top lists to compact per-method Parquet files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/final_benchmark/official/rankings"
OUT = ROOT / "article_followup/final_audit/rankings"
MANIFEST = ROOT / "article_followup/final_audit/rankings_manifest.json"
SCHEMA = pa.schema(
    [
        ("query_id", pa.string()),
        ("doc_id", pa.string()),
        ("rank", pa.int16()),
        ("score", pa.float64()),
    ]
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_rows(frame: pd.DataFrame, mode: str):
    for row in frame.itertuples(index=False):
        if mode == "fixed_candidates":
            candidates = json.loads(row.candidates_json)
            items = [(c["doc_id"], c["rrf_score"]) for c in candidates]
        else:
            items = list(zip(row.doc_ids, row.scores))
        if len({doc for doc, _ in items}) != len(items) or len(items) > (
            200 if mode in ("fixed_candidates", "math_bm25_notation_top200") else 100
        ):
            raise ValueError(f"Invalid top list for {mode}/{row.query_id}")
        for rank, (doc_id, score) in enumerate(items, 1):
            yield (str(row.query_id), str(doc_id), rank, float(score))


def main() -> None:
    if MANIFEST.exists():
        raise FileExistsError("Ranking export manifest already exists")
    freeze = json.loads(
        (ROOT / "data/final_benchmark/official/rankings_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    systems = list(freeze["systems"]) + [
        "fixed_candidates",
        "math_bm25_notation_top200",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for system in systems:
        path = OUT / f"{system}.parquet"
        if path.exists():
            raise FileExistsError(path)
        if system == "math_bm25_notation_top200":
            source_folder = ROOT / "article_followup/cache/top200"
            source_manifest = json.loads(
                (source_folder / "manifest.json").read_text(encoding="utf-8")
            )
            index_meta = json.loads(
                (BASE.parent / "indexes/math_bm25_notation.json").read_text(
                    encoding="utf-8"
                )
            )
            raw_manifest = json.loads(
                (ROOT / "reports/final_experiment_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            if (
                source_manifest["source_index_sha256"] != index_meta["sha256"]
                or source_manifest["source_query_sha256"]
                != raw_manifest["raw_files_sha256"][
                    "data/raw/mathnet_retrieve/easy/queries.jsonl"
                ]
                or source_manifest["source_corpus_sha256"]
                != raw_manifest["raw_files_sha256"][
                    "data/raw/mathnet_retrieve/easy/corpus.jsonl"
                ]
                or source_manifest["prefix_match_count"] != 15000
            ):
                raise ValueError("Top-200 rerun provenance mismatch")
        else:
            source_folder = BASE / system
            source_manifest = json.loads(
                (source_folder / "manifest.json").read_text(encoding="utf-8")
            )
            expected_manifest_sha = (
                freeze["candidate_pool_manifest_sha256"]
                if system == "fixed_candidates"
                else freeze["rankings"][system]
            )
            if sha(source_folder / "manifest.json") != expected_manifest_sha:
                raise ValueError(f"Frozen ranking manifest mismatch: {system}")
        writer = pq.ParquetWriter(path, SCHEMA, compression="zstd", compression_level=9)
        count = 0
        query_ids = set()
        try:
            for start in range(0, 15000, 200):
                chunk = f"chunk_{start:05d}.parquet"
                source_path = source_folder / chunk
                expected_sha = (
                    source_manifest["chunks_sha256"][chunk]
                    if system == "math_bm25_notation_top200"
                    else source_manifest["chunks"][str(start)]["sha256"]
                )
                if sha(source_path) != expected_sha:
                    raise ValueError(f"Frozen ranking chunk changed: {system}/{chunk}")
                frame = pd.read_parquet(source_path)
                if len(frame) != 200 or set(frame.query_id) & query_ids:
                    raise ValueError(
                        f"Query count/uniqueness failure: {system}/{chunk}"
                    )
                query_ids.update(frame.query_id)
                rows = list(source_rows(frame, system))
                columns = list(zip(*rows))
                table = pa.Table.from_arrays(
                    [
                        pa.array(values, type=field.type)
                        for values, field in zip(columns, SCHEMA)
                    ],
                    schema=SCHEMA,
                )
                writer.write_table(table)
                count += len(rows)
        finally:
            writer.close()
        if len(query_ids) != 15000:
            raise ValueError(f"Missing queries in {system}")
        files.append(
            {
                "system": system,
                "path": f"rankings/{system}.parquet",
                "bytes": path.stat().st_size,
                "sha256": sha(path),
                "queries": len(query_ids),
                "rows": count,
                "origin": "new_verified_top200"
                if system.endswith("top200")
                else "frozen_stage9_ranking_or_pool",
            }
        )
        print(
            f"exported {system}: {count} rows, {path.stat().st_size} bytes", flush=True
        )
    MANIFEST.write_text(
        json.dumps(
            {
                "status": "posthoc_public_text_free_derived_rankings",
                "release": "v1.0.1",
                "fingerprint": freeze["fingerprint"],
                "benchmark_revision": "f3ecc756a7487c1a08d7a4bde1158d4091dbeabc",
                "schema": "query_id:string,doc_id:string,rank:int16,score:float64",
                "score_direction": "higher_is_better_within_method_only; full_hybrid proof priority may outrank score; use exported rank",
                "score_semantics": "retrieval/ranker score, never probability of mathematical equivalence",
                "tie_break": "release rank order; opaque SHA-256 ID rule in stage9 for fusion and rerank ties; preserve exported rank",
                "id_mapping": "raw publisher IDs; no private mapping required; obtain qrels from pinned source",
                "attribution": "ShadenA/MathNet-Retrieve, CC BY 4.0 dataset card; source problem rights caveat; no conditions included",
                "files": files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"total bytes: {sum(item['bytes'] for item in files)}")


if __name__ == "__main__":
    main()
