"""Evaluate saved official rankings only after all label-blind outputs are sealed."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.evaluation.final_freeze import verify_freeze
from src.evaluation.final_runner import (
    FinalRunner,
    atomic_json,
    load_config,
    load_official_texts,
    sha256,
)

KS = (1, 5, 10, 100)
TIERS = ("easy", "medium", "hard")


def load_qrels(config: dict, query_ids: set[str], corpus_ids: set[str]):
    result = {}
    for tier, name in config["benchmark"]["qrels"].items():
        rows = {}
        with (ROOT / name).open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["score"] != 1:
                    raise ValueError("Nonbinary official qrel")
                qid, doc_id = item["query-id"], item["corpus-id"]
                if qid in rows:
                    raise ValueError("Multiple official golds per query")
                rows[qid] = doc_id
        if set(rows) != query_ids or not set(rows.values()) <= corpus_ids:
            raise ValueError(f"Invalid qrels for {tier}")
        result[tier] = rows
    if any(len({result[tier][qid] for tier in TIERS}) != 3 for qid in query_ids):
        raise ValueError("Expected three distinct official equivalents per query")
    return result


def _per_query(
    query_id: str,
    ids: list[str],
    gold: dict[str, dict[str, str]],
    oracle_pool: set[str] | None = None,
):
    if len(ids) != len(set(ids)) or len(ids) > 100:
        raise ValueError("Duplicate or oversized ranking")
    ranks = {doc_id: rank for rank, doc_id in enumerate(ids, 1)}
    all_gold = {gold[tier][query_id] for tier in TIERS}
    any_ranks = [ranks[doc_id] for doc_id in all_gold if doc_id in ranks]
    diagnostic = {}
    for k in KS:
        found = sum(rank <= k for rank in any_ranks)
        diagnostic[f"any_equivalent_hit@{k}"] = float(found > 0)
        diagnostic[f"any_equivalent_recall@{k}"] = found / 3
    rows = []
    for tier in TIERS:
        doc_id = gold[tier][query_id]
        rank = ranks.get(doc_id)
        row = {
            "query_id": query_id,
            "tier": tier,
            "gold_rank": rank if rank is not None else 0,
            "oracle_recall_candidates": float(doc_id in oracle_pool)
            if oracle_pool is not None
            else float("nan"),
            **diagnostic,
        }
        for k in KS:
            row[f"recall@{k}"] = float(rank is not None and rank <= k)
        row["mrr@10"] = 1 / rank if rank is not None and rank <= 10 else 0.0
        row["ndcg@10"] = (
            1 / math.log2(rank + 1) if rank is not None and rank <= 10 else 0.0
        )
        rows.append(row)
    return rows


def bootstrap_mean(
    values: np.ndarray, repeats: int, seed: int
) -> tuple[float, float, float]:
    difference = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(difference, return_counts=True)
    # Retrieval metrics are discrete (MRR@10 has finitely many ranks). Sampling
    # empirical outcome counts is exactly equivalent to query bootstrap here.
    if len(unique) <= 512:
        samples = rng.multinomial(len(difference), counts / counts.sum(), size=repeats)
        means = samples @ unique / len(difference)
    else:
        parts = []
        for _ in range(0, repeats, 200):
            size = min(200, repeats - len(parts) * 200)
            indices = rng.integers(
                0, len(difference), size=(size, len(difference)), dtype=np.int32
            )
            parts.append(difference[indices].mean(axis=1))
        means = np.concatenate(parts)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def _paired(per_query: pd.DataFrame, config: dict) -> pd.DataFrame:
    comparisons = [
        ("H1", "math_bm25_variables", "math_bm25_raw"),
        ("H2_B_vs_frozen", "e5_b", "frozen_e5"),
        ("H2_B_vs_A", "e5_b", "e5_a"),
        ("H3", "ranker_math", "ranker_all_retrieval"),
        ("H4", "full_hybrid", "e5_c"),
        ("H4_vs_symbolic", "full_hybrid", "symbolic"),
        ("math_tokenizer", "math_bm25_notation", "bm25"),
        ("fine_tuning_C", "e5_c", "frozen_e5"),
        ("symbolic_contribution", "rrf_all", "e5_c"),
        ("fusion_vs_symbolic", "rrf_all", "symbolic"),
        ("catboost_contribution", "ranker_all_retrieval", "rrf_all"),
        ("math_pair_features", "ranker_math", "ranker_all_retrieval"),
    ]
    results = []
    settings = config["analysis"]
    for tier in TIERS:
        subset = per_query[per_query.tier == tier]
        for label, treatment, control in comparisons:
            for metric in ("recall@1", "recall@10", "mrr@10"):
                pivot = subset.pivot(index="query_id", columns="system", values=metric)
                difference = (pivot[treatment] - pivot[control]).to_numpy()
                delta, low, high = bootstrap_mean(
                    difference,
                    settings["bootstrap_repeats"],
                    settings["bootstrap_seed"],
                )
                results.append(
                    {
                        "comparison": label,
                        "tier": tier,
                        "treatment": treatment,
                        "control": control,
                        "metric": metric,
                        "difference": delta,
                        "ci95_low": low,
                        "ci95_high": high,
                        "bootstrap_repeats": settings["bootstrap_repeats"],
                    }
                )
    return pd.DataFrame(results)


def main():
    config = load_config()
    frozen = verify_freeze(check_raw=False)
    base = ROOT / config["output"]["folder"] / "official"
    manifest_path = base / "rankings_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Official rankings are incomplete; qrels remain unopened"
        )
    corpus, queries = load_official_texts(config)
    runner = FinalRunner(config, corpus, queries, base, frozen["freeze_id"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest["fingerprint"] != frozen["freeze_id"]
        or manifest["systems"] != config["retrieval"]["systems"]
    ):
        raise ValueError("Sealed ranking manifest differs from freeze")
    for system in manifest["systems"]:
        store = runner.store(system)
        if (
            not store.all_complete()
            or sha256(store.manifest_path) != manifest["rankings"][system]
        ):
            raise ValueError(f"Unsealed or modified rankings: {system}")
    pool_store = runner.store("fixed_candidates")
    if (
        not pool_store.all_complete()
        or sha256(pool_store.manifest_path)
        != manifest["candidate_pool_manifest_sha256"]
    ):
        raise ValueError("Fixed candidate pool is incomplete")
    # This is the first point in final evaluation that opens official qrels.
    verify_freeze(check_raw=True)
    gold = load_qrels(config, set(runner.query_ids), set(runner.corpus_ids))
    per_query_folder = ROOT / "reports/final_per_query"
    per_query_folder.mkdir(parents=True, exist_ok=True)
    all_aggregate = []
    per_model = []
    for system in manifest["systems"]:
        store = runner.store(system)
        summary = json.loads(
            (base / "summaries" / f"{system}.json").read_text(encoding="utf-8")
        )
        records = []
        for start, end in store.spans():
            ranking = store.read(start, end)
            pool_frame = pool_store.read(start, end)
            pools = {
                row.query_id: {
                    item["doc_id"] for item in json.loads(row.candidates_json)
                }
                for row in pool_frame.itertuples()
            }
            for row in ranking.itertuples():
                if len(row.doc_ids) != config["retrieval"]["top_k"]:
                    raise ValueError(
                        f"Incomplete top-K ranking: {system}, {row.query_id}"
                    )
                rows = _per_query(
                    row.query_id,
                    list(row.doc_ids),
                    gold,
                    pools[row.query_id]
                    if system
                    in {
                        "rrf_all",
                        "ranker_text",
                        "ranker_all_retrieval",
                        "ranker_math",
                        "full_hybrid",
                    }
                    else None,
                )
                for item in rows:
                    item["system"] = system
                records.extend(rows)
        frame = pd.DataFrame(records)
        frame.to_parquet(per_query_folder / f"{system}.parquet", index=False)
        per_model.append(frame)
        for tier, group in frame.groupby("tier"):
            numeric = (
                [f"recall@{k}" for k in KS]
                + ["mrr@10", "ndcg@10"]
                + [f"any_equivalent_hit@{k}" for k in KS]
                + [f"any_equivalent_recall@{k}" for k in KS]
            )
            row = {
                "system": system,
                "tier": tier,
                "queries": len(group),
                **{name: float(group[name].mean()) for name in numeric},
                "oracle_recall_candidates": float(group.oracle_recall_candidates.mean())
                if group.oracle_recall_candidates.notna().any()
                else float("nan"),
                **{
                    key: summary.get(key)
                    for key in (
                        "latency_p50_ms",
                        "latency_p95_ms",
                        "batch_throughput_qps",
                        "sequential_throughput_qps",
                        "build_seconds",
                        "index_bytes",
                        "peak_rss_mb",
                        "peak_vram_mb",
                    )
                },
            }
            all_aggregate.append(row)
        print(f"evaluated {system}", flush=True)
    result = pd.DataFrame(all_aggregate)
    means = result.groupby("system", as_index=False).mean(numeric_only=True)
    means["tier"] = "mean_three_levels"
    means["queries"] = len(queries)
    result = pd.concat([result, means[result.columns]], ignore_index=True)
    result.to_csv(ROOT / "reports/final_results.csv", index=False)
    per_query = pd.concat(per_model, ignore_index=True)
    ablation = _paired(per_query, config)
    ablation.to_csv(ROOT / "reports/final_ablation.csv", index=False)
    # Paired easy-hard gap reduction is diagnostic for H5; tier transformations
    # have no expert-labelled per-query notation/form category.
    pivot = per_query[per_query.system.isin(("frozen_e5", "e5_c"))].pivot(
        index="query_id", columns=["system", "tier"], values="recall@10"
    )
    gap = (
        (pivot[("frozen_e5", "easy")] - pivot[("frozen_e5", "hard")])
        - (pivot[("e5_c", "easy")] - pivot[("e5_c", "hard")])
    ).to_numpy()
    delta, low, high = bootstrap_mean(
        gap,
        config["analysis"]["bootstrap_repeats"],
        config["analysis"]["bootstrap_seed"],
    )
    atomic_json(
        ROOT / "reports/final_h5_diagnostic.json",
        {
            "paired_easy_hard_gap_reduction": delta,
            "ci95_low": low,
            "ci95_high": high,
            "queries": len(gap),
            "interpretation": "document tier reformulation, not isolated query notation or wording",
        },
    )
    atomic_json(
        ROOT / "reports/final_metrics_manifest.json",
        {
            "freeze_id": frozen["freeze_id"],
            "rankings_manifest_sha256": sha256(manifest_path),
            "qrels_sha256": {
                tier: sha256(ROOT / name)
                for tier, name in config["benchmark"]["qrels"].items()
            },
            "outputs_sha256": {
                name: sha256(ROOT / "reports" / name)
                for name in (
                    "final_results.csv",
                    "final_ablation.csv",
                    "final_h5_diagnostic.json",
                )
            },
            "per_query_files_sha256": {
                file.name: sha256(file) for file in per_query_folder.glob("*.parquet")
            },
        },
    )
    print(
        result[["system", "tier", "recall@10", "mrr@10"]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
