"""Rebuild Math BM25 notation top-200 from the frozen official index only.

Output is local cache, never a replacement of Stage 9 rankings. The first 100
IDs and scores of every query must match the frozen release before saving.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_runner import filter_self, opaque_id  # noqa: E402

BASE = ROOT / "data/final_benchmark/official"
OUT = ROOT / "article_followup/cache/top200"
INDEX = BASE / "indexes/math_bm25_notation.joblib"
QUERY = ROOT / "data/raw/mathnet_retrieve/easy/queries.jsonl"
CORPUS = ROOT / "data/raw/mathnet_retrieve/easy/corpus.jsonl"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    meta = json.loads(
        (BASE / "indexes/math_bm25_notation.json").read_text(encoding="utf-8")
    )
    if sha(INDEX) != meta["sha256"]:
        raise ValueError("Frozen Math BM25 index checksum mismatch")
    manifest = json.loads(
        (ROOT / "reports/final_experiment_manifest.json").read_text(encoding="utf-8")
    )
    expected = manifest["raw_files_sha256"]
    if sha(QUERY) != expected[str(QUERY.relative_to(ROOT)).replace("\\", "/")]:
        raise ValueError("Query checksum mismatch")
    if sha(CORPUS) != expected[str(CORPUS.relative_to(ROOT)).replace("\\", "/")]:
        raise ValueError("Corpus checksum mismatch")
    with QUERY.open(encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]
    with CORPUS.open(encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f]
    opaque_to_raw = {opaque_id(row["_id"]): row["_id"] for row in corpus}
    if len(queries) != 15000 or len(opaque_to_raw) != 117088:
        raise ValueError("Unexpected official input sizes")
    model = joblib.load(INDEX)
    if len(model.ids) != len(corpus) or set(model.ids) != set(opaque_to_raw):
        raise ValueError("Frozen index IDs differ from corpus")
    OUT.mkdir(parents=True, exist_ok=True)
    for row in queries[:5]:
        model.search(row["text"], 201)
    chunks = {}
    total_query_ms = 0.0
    for start in range(0, len(queries), 200):
        name = f"chunk_{start:05d}.parquet"
        target = OUT / name
        frozen = pd.read_parquet(BASE / "rankings/math_bm25_notation" / name)
        if target.exists():
            saved = pd.read_parquet(target)
            if list(saved.query_id) != list(frozen.query_id) or any(
                list(a[:100]) != list(b) for a, b in zip(saved.doc_ids, frozen.doc_ids)
            ):
                raise ValueError(
                    f"Existing top200 cache does not match frozen top100: {name}"
                )
        else:
            rows = []
            for query, reference in zip(
                queries[start : start + 200], frozen.itertuples(index=False)
            ):
                if query["_id"] != reference.query_id:
                    raise ValueError("Query order differs from frozen ranking")
                t0 = time.perf_counter_ns()
                hits = filter_self(
                    model.search(query["text"], 201), opaque_id(query["_id"]), 200
                )
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                raw_ids = [opaque_to_raw[hit.doc_id] for hit in hits]
                scores = [float(hit.score) for hit in hits]
                if raw_ids[:100] != list(reference.doc_ids) or not np.allclose(
                    scores[:100], reference.scores, rtol=0, atol=1e-5
                ):
                    raise ValueError(
                        f"Top200 prefix does not reproduce frozen top100: {query['_id']}"
                    )
                rows.append(
                    {
                        "query_id": query["_id"],
                        "doc_ids": raw_ids,
                        "scores": scores,
                        "latency_ms": elapsed_ms,
                    }
                )
                total_query_ms += elapsed_ms
            pd.DataFrame(rows).to_parquet(target, index=False)
        chunks[name] = sha(target)
        if start % 2000 == 0:
            print(f"top200 {start + len(frozen)}/{len(queries)}", flush=True)
    result = {
        "status": "posthoc_diagnostic_only",
        "queries": len(queries),
        "prefix_match_count": len(queries),
        "top_k": 200,
        "source_index_sha256": sha(INDEX),
        "source_query_sha256": sha(QUERY),
        "source_corpus_sha256": sha(CORPUS),
        "chunks_sha256": chunks,
        "fresh_query_time_ms": total_query_ms,
        "latency_note": "New local sequential top200 rerun; not interchangeable with frozen Stage 9 top100 timing",
    }
    (OUT / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "queries": len(queries),
                "chunks": len(chunks),
                "fresh_query_time_ms": total_query_ms,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
