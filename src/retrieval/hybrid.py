"""Two-stage candidate generation with fixed, auditable fusion pools."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import BaseRetriever, Document, SearchHit
from .fusion import Candidate, fuse


@dataclass(frozen=True)
class CandidateBatch:
    candidates: list[Candidate]
    results: dict[str, list[SearchHit]]
    latency_ms: float
    source_ms: dict[str, float]


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        retrievers: Mapping[str, BaseRetriever],
        *,
        source_k: int = 100,
        budget: int = 150,
        rrf_k: int = 60,
    ):
        if not retrievers or source_k < 1 or budget < 1:
            raise ValueError("Nonempty retrievers and positive budgets required")
        self.retrievers = dict(retrievers)
        self.source_k = source_k
        self.budget = budget
        self.rrf_k = rrf_k

    def fit(self, corpus: Sequence[Document]) -> "HybridRetriever":
        for model in self.retrievers.values():
            model.fit(corpus)
        return self

    def candidates(
        self,
        query: str,
        *,
        source_k: int | None = None,
        budget: int | None = None,
        sources: Sequence[str] | None = None,
    ) -> CandidateBatch:
        start = time.perf_counter_ns()
        names = tuple(sources) if sources is not None else tuple(self.retrievers)
        k = source_k or self.source_k
        results = {}
        source_ms = {}
        for name in names:
            source_start = time.perf_counter_ns()
            results[name] = self.retrievers[name].search(query, k)
            source_ms[name] = (time.perf_counter_ns() - source_start) / 1e6
        merged = fuse(
            results, rrf_k=self.rrf_k, budget=budget or self.budget, sources=names
        )
        return CandidateBatch(
            merged, results, (time.perf_counter_ns() - start) / 1e6, source_ms
        )

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        batch = self.candidates(query, budget=max(top_k, self.budget))
        return [
            SearchHit(item.doc_id, rank, item.rrf_score)
            for rank, item in enumerate(batch.candidates[:top_k], 1)
        ]


class TwoStageRetriever(BaseRetriever):
    """Search API for an already trained ranker over a fixed hybrid candidate pool."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        auxiliary: Mapping[str, BaseRetriever],
        ranker,
        feature_names: Sequence[str],
        *,
        proof_priority: bool = False,
    ):
        self.hybrid = hybrid
        self.auxiliary = dict(auxiliary)
        self.ranker = ranker
        self.feature_names = tuple(feature_names)
        self.proof_priority = proof_priority
        self.extractor = None
        self.texts: dict[str, str] = {}

    def fit(self, corpus: Sequence[Document]) -> "TwoStageRetriever":
        from src.features.ranking_features import RankingFeatureExtractor

        self.hybrid.fit(corpus)
        for model in self.auxiliary.values():
            model.fit(corpus)
        self.extractor = RankingFeatureExtractor(corpus)
        self.texts = {doc.doc_id: doc.text for doc in corpus}
        return self

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        from src.ranking.symbolic_confidence import whole_task_proven

        if self.extractor is None:
            raise RuntimeError("Call fit before search")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        batch = self.hybrid.candidates(query, budget=max(top_k, self.hybrid.budget))
        results = dict(batch.results)
        for name, model in self.auxiliary.items():
            results[name] = model.search(query, self.hybrid.source_k)
        rows = self.extractor.extract(query, batch.candidates, results)
        features = pd.DataFrame(rows).loc[:, self.feature_names]
        scores = np.asarray(self.ranker.predict(features), dtype=float)
        if len(scores) != len(batch.candidates) or not np.isfinite(scores).all():
            raise ValueError("Invalid reranker scores")
        ranked = []
        for candidate, features_row, score in zip(batch.candidates, rows, scores):
            priority = self.proof_priority and whole_task_proven(
                query,
                self.texts[candidate.doc_id],
                equivalent=bool(features_row["equivalent_proven"]),
                parser_coverage=features_row["parser_coverage"],
            )
            ranked.append((bool(priority), float(score), candidate.doc_id))
        ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return [
            SearchHit(doc_id, rank, score)
            for rank, (_, score, doc_id) in enumerate(ranked[:top_k], 1)
        ]
