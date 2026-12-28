"""Produce frozen official rankings without reading qrels or metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

from src.evaluation.final_freeze import verify_freeze
from src.evaluation.final_runner import (
    DENSE_SYSTEMS,
    RANKER_SYSTEMS,
    SPARSE_SYSTEMS,
    FinalRunner,
    atomic_json,
    load_config,
    load_official_texts,
    sha256,
)
from src.retrieval.base import Document


def _dev_texts():
    folder = ROOT / "data/processed/baseline_dev"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = folder / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Independent dev changed: {path}")
    corpus = [
        Document(row["doc_id"], row["text"])
        for row in pq.read_table(folder / "corpus.parquet").to_pylist()
    ]
    queries = [
        Document(row["query_id"], row["text"])
        for row in pq.read_table(folder / "queries.parquet").to_pylist()
    ]
    return corpus, queries, sha256(folder / "manifest.json")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke-dev",
        action="store_true",
        help="Run all systems on independent dev without qrels",
    )
    mode.add_argument(
        "--official", action="store_true", help="Run the frozen full official corpus"
    )
    parser.add_argument(
        "--stop-after",
        choices=["sparse", "dense", "symbolic", "fusion", "rankers"],
        default="rankers",
        help="Useful for resumable long runs",
    )
    args = parser.parse_args()
    config = load_config()
    if args.official:
        frozen = verify_freeze(check_raw=True)
        corpus, queries = load_official_texts(config)
        fingerprint = frozen["freeze_id"]
        base = ROOT / config["output"]["folder"] / "official"
    else:
        corpus, queries, dev_digest = _dev_texts()
        fingerprint = hashlib.sha256(
            (
                dev_digest
                + sha256(ROOT / "configs/final_benchmark.yaml")
                + sha256(ROOT / "src/evaluation/final_runner.py")
            ).encode()
        ).hexdigest()[:16]
        base = ROOT / config["output"]["folder"] / "dev_smoke" / fingerprint
    runner = FinalRunner(config, corpus, queries, base, fingerprint)
    print(
        f"mode={'official' if args.official else 'dev_smoke'} corpus={len(corpus)} "
        f"queries={len(queries)} fingerprint={fingerprint}",
        flush=True,
    )
    for name in (
        "tfidf_word",
        "bm25",
        "math_bm25_raw",
        "math_bm25_notation",
        "math_bm25_variables",
    ):
        runner.run_sparse(name)
    if args.stop_after == "sparse":
        return
    for name in DENSE_SYSTEMS:
        runner.run_dense(name)
    if args.stop_after == "dense":
        return
    runner.run_sparse("symbolic")
    if args.stop_after == "symbolic":
        return
    runner.run_fusion()
    if args.stop_after == "fusion":
        return
    runner.run_rankers()
    systems = config["retrieval"]["systems"]
    if set(systems) != set(SPARSE_SYSTEMS) | set(DENSE_SYSTEMS) | {"rrf_all"} | set(
        RANKER_SYSTEMS
    ):
        raise ValueError("Configured systems do not match implemented systems")
    output = {
        "mode": "official" if args.official else "dev_smoke",
        "fingerprint": fingerprint,
        "corpus_count": len(corpus),
        "query_count": len(queries),
        "systems": systems,
        "rankings": {
            name: sha256(runner.store(name).manifest_path) for name in systems
        },
        "candidate_pool_manifest_sha256": sha256(
            runner.store("fixed_candidates").manifest_path
        ),
        "summaries": {
            name: sha256(base / "summaries" / f"{name}.json") for name in systems
        },
    }
    if not all(runner.store(name).all_complete() for name in systems):
        raise ValueError("Not all rankings are complete")
    atomic_json(base / "rankings_manifest.json", output)
    print(
        f"All label-blind rankings saved: {base / 'rankings_manifest.json'}", flush=True
    )


if __name__ == "__main__":
    main()
