"""Deterministic candidate union and reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .base import SearchHit


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    scores: dict[str, float | None]
    ranks: dict[str, int | None]
    rrf_score: float
    source_count: int


def fuse(
    results: Mapping[str, Sequence[SearchHit]],
    *,
    rrf_k: int = 60,
    budget: int | None = None,
    sources: Sequence[str] | None = None,
    tie_key: Callable[[str], str] | None = None,
) -> list[Candidate]:
    if rrf_k < 1 or budget is not None and budget < 1:
        raise ValueError("rrf_k and budget must be positive")
    names = tuple(sources) if sources is not None else tuple(results)
    if len(set(names)) != len(names) or any(name not in results for name in names):
        raise ValueError("Invalid fusion sources")
    by_id: dict[str, dict[str, SearchHit]] = {}
    for name in names:
        for hit in results[name]:
            if hit.rank < 1:
                raise ValueError("Retriever ranks must be positive")
            previous = by_id.setdefault(hit.doc_id, {}).get(name)
            if previous is None or (hit.rank, -hit.score) < (
                previous.rank,
                -previous.score,
            ):
                by_id[hit.doc_id][name] = hit
    candidates = []
    for doc_id, found in by_id.items():
        ranks = {name: found[name].rank if name in found else None for name in names}
        scores = {name: found[name].score if name in found else None for name in names}
        score = sum(1 / (rrf_k + hit.rank) for hit in found.values())
        candidates.append(Candidate(doc_id, scores, ranks, score, len(found)))
    candidates.sort(
        key=lambda c: (
            -c.rrf_score,
            -c.source_count,
            min(rank for rank in c.ranks.values() if rank is not None),
            tie_key(c.doc_id) if tie_key else c.doc_id,
        )
    )
    return candidates[:budget]
