"""Per-query and macro retrieval metrics with deterministic duplicate handling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.retrieval.base import SearchHit

KS = (1, 5, 10, 100)


def unique_ranking(hits: Sequence[SearchHit]) -> list[str]:
    """Keep the first occurrence of each ID, compacting repeated results."""
    seen = set()
    ids = []
    for hit in hits:
        if hit.doc_id not in seen:
            seen.add(hit.doc_id)
            ids.append(hit.doc_id)
    return ids


def query_metrics(
    hits: Sequence[SearchHit], qrels: Mapping[str, float], ks: tuple[int, ...] = KS
) -> dict[str, float | int | None]:
    relevant = {doc_id: gain for doc_id, gain in qrels.items() if gain > 0}
    if not relevant:
        raise ValueError("Every evaluated query needs a positive qrel")
    ranking = unique_ranking(hits)
    result: dict[str, float | int | None] = {}
    for k in ks:
        found = [doc_id for doc_id in ranking[:k] if doc_id in relevant]
        result[f"hit@{k}"] = float(bool(found))
        result[f"recall@{k}"] = len(found) / len(relevant)
    first_rank = next(
        (i for i, doc_id in enumerate(ranking[:10], 1) if doc_id in relevant), None
    )
    result["first_relevant_rank"] = first_rank
    result["mrr@10"] = 1 / first_rank if first_rank else 0.0
    dcg = sum(
        (2 ** relevant[doc_id] - 1) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranking[:10], 1)
        if doc_id in relevant
    )
    ideal = sum(
        (2**gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(sorted(relevant.values(), reverse=True)[:10], 1)
    )
    result["ndcg@10"] = dcg / ideal if ideal else 0.0
    return result


def macro_average(rows: Sequence[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("No queries to aggregate")
    keys = [
        key
        for key in rows[0]
        if key.startswith(("hit@", "recall@")) or key in {"mrr@10", "ndcg@10"}
    ]
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}
