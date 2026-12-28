"""Verified benchmark loading, integrity checks, and model timing."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq

from src.retrieval.base import Document

from .metrics import macro_average, query_metrics


def load_verified_dev(
    folder: Path,
) -> tuple[list[Document], list[dict], dict[str, dict[str, int]]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = folder / item["path"]
        if (
            path.stat().st_size != item["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Invalid verified dev file: {path}")
    corpus = pq.read_table(folder / "corpus.parquet").to_pylist()
    queries = pq.read_table(folder / "queries.parquet").to_pylist()
    qrel_rows = pq.read_table(folder / "qrels.parquet").to_pylist()
    if any(
        row["verification_status"] != "symbolically_verified"
        for row in corpus + queries + qrel_rows
    ):
        raise ValueError("Unverified rows are prohibited")
    doc_ids = {row["doc_id"] for row in corpus}
    query_ids = {row["query_id"] for row in queries}
    if len(doc_ids) != len(corpus) or len(query_ids) != len(queries):
        raise ValueError("Duplicate benchmark IDs")
    if len({row["family_id"] for row in queries}) != len(queries):
        raise ValueError("Query families are not independent")
    counts = Counter(row["query_id"] for row in qrel_rows)
    if set(counts) != query_ids or any(n != 1 for n in counts.values()):
        raise ValueError("Expected one verified positive per query")
    if any(row["doc_id"] not in doc_ids or row["score"] != 1 for row in qrel_rows):
        raise ValueError("Dangling or nonpositive qrels")
    qrels = {row["query_id"]: {row["doc_id"]: row["score"]} for row in qrel_rows}
    # Only opaque ID and text pass to the model. Role, family, and qrels remain external.
    documents = [Document(row["doc_id"], row["text"]) for row in corpus]
    return documents, queries, qrels


def evaluate_model(
    model,
    documents: list[Document],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    index_path: Path,
    warmup: int = 5,
    top_k: int = 100,
) -> tuple[dict, list[dict], list[dict]]:
    if top_k < 100:
        raise ValueError("top_k must be at least 100 for Recall@100")
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    model.fit(documents)
    build_seconds = time.perf_counter() - start
    rss_after_fit = process.memory_info().rss
    model.save(index_path)
    for row in queries[:warmup]:
        model.search(row["text"], top_k)
    per_query, predictions, latencies = [], [], []
    max_rss = rss_after_fit
    for row in queries:
        start = time.perf_counter_ns()
        hits = model.search(row["text"], top_k)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        max_rss = max(max_rss, process.memory_info().rss)
        qid = row["query_id"]
        metrics = query_metrics(hits, qrels[qid])
        per_query.append(
            {
                "query_id": qid,
                "task_kind": row["task_kind"],
                "latency_ms": elapsed_ms,
                **metrics,
            }
        )
        predictions.append(
            {
                "query_id": qid,
                "hits": [
                    {"doc_id": hit.doc_id, "rank": hit.rank, "score": hit.score}
                    for hit in hits
                ],
            }
        )
        latencies.append(elapsed_ms)
    summary = macro_average(per_query)
    summary.update(
        {
            "build_seconds": build_seconds,
            "index_bytes": index_path.stat().st_size,
            "rss_before_mb": rss_before / 2**20,
            "rss_after_fit_mb": rss_after_fit / 2**20,
            "observed_peak_rss_mb": max_rss / 2**20,
            "rss_fit_delta_mb": (rss_after_fit - rss_before) / 2**20,
            "latency_p50_ms": float(np.percentile(latencies, 50)),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "queries": len(queries),
            "documents": len(documents),
        }
    )
    return summary, per_query, predictions
