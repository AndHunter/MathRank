"""Partition all 15,000 hard queries using the frozen hybrid pool and top-10."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"


def main() -> None:
    public = ROOT / "article_followup/final_audit/hybrid_per_query.parquet"
    source = (
        public
        if public.exists()
        else ROOT / "article_followup/cache/hybrid_per_query.parquet"
    )
    frame = pd.read_parquet(source)
    frame = frame[(frame.tier == "hard") & (frame.variant == "original_ranker_math")]
    if len(frame) != 15000 or frame.query_id.nunique() != 15000:
        raise ValueError("Missing or duplicate hard queries")
    conditions = {
        "not_in_source_union": frame.gold_in_union.eq(0),
        "lost_by_pool_200": frame.gold_in_union.eq(1) & frame.gold_in_pool200.eq(0),
        "in_pool_below_final_top10": frame.gold_in_pool200.eq(1)
        & ~frame.gold_rank.between(1, 10),
        "in_final_top10": frame.gold_rank.between(1, 10),
    }
    rows = [
        {
            "stage": name,
            "queries": int(mask.sum()),
            "share": float(mask.mean()),
            "definition": definition,
        }
        for (name, mask), definition in zip(
            conditions.items(),
            (
                "hard gold absent from union of original three source top-100",
                "hard gold in source union but removed by RRF pool budget 200",
                "hard gold present in fixed pool 200 but absent from final CatBoost top-10; includes RRF misses",
                "hard gold in final CatBoost top-10",
            ),
        )
    ]
    counts = [row["queries"] for row in rows]
    if counts != [9005, 437, 4926, 632] or sum(counts) != 15000:
        raise ValueError(f"Partition differs from frozen diagnostic: {counts}")
    transitions = pd.read_csv(ROOT / "article_followup/rank_transitions.csv")
    pair = transitions[
        (transitions.tier == "hard")
        & (transitions.variant == "original_ranker_math")
        & (transitions.reference == "original_rrf_all")
    ].iloc[0]
    if (int(pair.reference_only), int(pair.variant_only)) != (898, 223):
        raise ValueError("RRF/CatBoost paired transitions changed")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "hybrid_failure_breakdown.csv", index=False)
    (OUT / "hybrid_failure_breakdown.json").write_text(
        json.dumps(
            {
                "partition": dict(zip(conditions, counts)),
                "rrf_to_catboost_lost_top10": 898,
                "rrf_to_catboost_gained_top10": 223,
                "status": "posthoc_opened_official_test",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"counts": counts, "paired_loss": 898, "paired_gain": 223}))


if __name__ == "__main__":
    main()
