"""Recompute published post-hoc metrics from the text-free per-query table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup"


def metrics(ranks: np.ndarray) -> dict[str, float]:
    result = {
        f"recall@{k}": float(np.mean((ranks > 0) & (ranks <= k)))
        for k in (1, 5, 10, 100)
    }
    result["mrr@10"] = float(
        np.mean(np.where((ranks > 0) & (ranks <= 10), 1 / np.maximum(ranks, 1), 0))
    )
    result["ndcg@10"] = float(
        np.mean(
            np.where(
                (ranks > 0) & (ranks <= 10), 1 / np.log2(np.maximum(ranks, 1) + 1), 0
            )
        )
    )
    return result


def main() -> None:
    frame = pd.read_parquet(OUT / "final_audit/hybrid_per_query.parquet")
    reference = pd.read_csv(OUT / "hybrid_ablation.csv")
    if (
        len(frame) != 450000
        or frame.groupby(["tier", "variant"]).query_id.nunique().ne(15000).any()
    ):
        raise ValueError("Per-query table missing or contains duplicate queries")
    for (tier, variant), group in frame.groupby(["tier", "variant"]):
        row = reference[(reference.tier == tier) & (reference.variant == variant)].iloc[
            0
        ]
        actual = metrics(group.gold_rank.to_numpy())
        if any(abs(actual[key] - row[key]) > 1e-12 for key in actual):
            raise ValueError(f"Published metrics differ: {tier}/{variant}")
        if abs(float(group.gold_in_union.mean()) - row.oracle_recall_union) > 1e-12:
            raise ValueError("Published union oracle differs")
        if abs(float(group.gold_in_pool200.mean()) - row.oracle_recall_pool200) > 1e-12:
            raise ValueError("Published pool oracle differs")
    hard = frame[(frame.tier == "hard") & (frame.variant == "original_ranker_math")]
    counts = [
        int(hard.gold_in_union.eq(0).sum()),
        int((hard.gold_in_union.eq(1) & hard.gold_in_pool200.eq(0)).sum()),
        int((hard.gold_in_pool200.eq(1) & ~hard.gold_rank.between(1, 10)).sum()),
        int(hard.gold_rank.between(1, 10).sum()),
    ]
    if counts != [9005, 437, 4926, 632]:
        raise ValueError(f"Failure partition differs: {counts}")
    print(f"verified 30 variant/tier groups and hard partition {counts}")


if __name__ == "__main__":
    main()
