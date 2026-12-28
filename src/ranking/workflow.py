"""Shared, label-free retrieval and feature extraction for stage 8."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from src.features.ranking_features import RankingFeatureExtractor
from src.models.encoder import EncoderSpec
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.symbolic import SymbolicRetriever

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs/ranking.yaml").read_text(encoding="utf-8"))


def path(config: dict, key: str) -> Path:
    return ROOT / config["paths"][key]


def make_retrievers(
    config: dict, corpus: list[Document]
) -> tuple[HybridRetriever, dict, dict]:
    info = config["model"]
    base = dict(
        model_id=info["model_id"],
        revision=info["revision"],
        family="e5",
        max_length=info["max_length"],
        batch_size=info["batch_size"],
        device=info["device"],
    )
    stage7 = json.loads(path(config, "stage7_manifest").read_text(encoding="utf-8"))
    selected = next(
        row for row in stage7["models"] if row["model_id"] == info["selected"]
    )
    export = path(config, "fine_tuned_export")
    if sha256(export / "model.safetensors") != selected["weights_sha256"]:
        raise ValueError("E5-C checkpoint hash mismatch")
    cache = path(config, "model_cache")
    embeddings = path(config, "embedding_cache")
    models = {
        "math_bm25": MathAwareBM25Retriever(),
        "e5_c": DenseRetriever(
            EncoderSpec(
                **base,
                local_path=str(export),
                artifact_sha256=selected["weights_sha256"],
            ),
            cache,
            embeddings,
        ),
        "symbolic": SymbolicRetriever(),
        "bm25": BM25Retriever(),
        "frozen_e5": DenseRetriever(EncoderSpec(**base), cache, embeddings),
    }
    build = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(corpus)
        build[name] = time.perf_counter() - start
    primary = {name: models[name] for name in ("math_bm25", "e5_c", "symbolic")}
    hybrid = HybridRetriever(
        primary,
        source_k=config["candidate"]["source_k"],
        budget=config["candidate"]["budget"],
        rrf_k=config["candidate"]["rrf_k"],
    )
    return hybrid, models, build


def make_feature_rows(
    config: dict,
    corpus: list[Document],
    queries: list[dict],
    qrels: dict[str, dict[str, int]] | None = None,
):
    hybrid, models, build = make_retrievers(config, corpus)
    extractor = RankingFeatureExtractor(corpus)
    source_k = config["candidate"]["source_k"]
    records, timings, pools = [], [], []
    for number, query in enumerate(queries, 1):
        qid = query["query_id"]
        start = time.perf_counter_ns()
        batch = hybrid.candidates(query["text"])
        results = dict(batch.results)
        source_ms = dict(batch.source_ms)
        for name in ("bm25", "frozen_e5"):
            source_start = time.perf_counter_ns()
            results[name] = models[name].search(query["text"], source_k)
            source_ms[name] = (time.perf_counter_ns() - source_start) / 1e6
        retrieval_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        features = extractor.extract(query["text"], batch.candidates, results)
        feature_ms = (time.perf_counter_ns() - start) / 1e6
        for rank, (candidate, feature) in enumerate(zip(batch.candidates, features), 1):
            row = {
                "query_id": qid,
                "document_id": candidate.doc_id,
                "group_id": qid,
                "candidate_rank": rank,
                **feature,
            }
            if qrels is not None:
                row["relevance"] = int(qrels[qid].get(candidate.doc_id, 0))
            records.append(row)
            pools.append(
                {
                    "query_id": qid,
                    "document_id": candidate.doc_id,
                    "rrf_score": candidate.rrf_score,
                    "ranks": json.dumps(candidate.ranks, sort_keys=True),
                    "scores": json.dumps(candidate.scores, sort_keys=True),
                }
            )
        timings.append(
            {
                "query_id": qid,
                "retrieval_ms": retrieval_ms,
                "feature_ms": feature_ms,
                "pool_size": len(batch.candidates),
                "source_ms": source_ms,
                "source_results": {
                    name: [(hit.doc_id, hit.rank, hit.score) for hit in hits]
                    for name, hits in results.items()
                },
            }
        )
        if number % 40 == 0:
            print(f"features: {number}/{len(queries)}", flush=True)
    return pd.DataFrame(records), pd.DataFrame(pools), timings, build
