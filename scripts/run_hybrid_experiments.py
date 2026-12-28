"""Evaluate fixed stage-8 systems on the two existing independent dev sets."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from src.evaluation.benchmark import load_verified_dev
from src.evaluation.metrics import macro_average, query_metrics
from src.features.equivalence import canonical_signature
from src.features.ranking_features import (
    ALL_FEATURES,
    ALL_RETRIEVAL_TEXT_FEATURES,
    BASE_FEATURES,
)
from src.preprocessing.math_parser import parse_problem
from src.ranking.symbolic_confidence import whole_task_proven
from src.ranking.workflow import load_config, make_feature_rows, path, sha256
from src.retrieval.base import SearchHit
from src.retrieval.fusion import fuse

FUSIONS = {
    "rrf_sparse_dense": ("math_bm25", "e5_c"),
    "rrf_sparse_symbolic": ("math_bm25", "symbolic"),
    "rrf_dense_symbolic": ("e5_c", "symbolic"),
    "rrf_all": ("math_bm25", "e5_c", "symbolic"),
    "rrf_frozen_fixed_pool": ("math_bm25", "frozen_e5", "symbolic"),
}


def _rank_scores(
    frame: pd.DataFrame, scores: np.ndarray, *, priority: np.ndarray | None = None
):
    order = pd.DataFrame(
        {
            "document_id": frame.document_id.to_numpy(),
            "score": scores,
            "priority": priority if priority is not None else np.zeros(len(frame)),
        }
    )
    order = order.sort_values(
        ["priority", "score", "document_id"], ascending=[False, False, True]
    )
    return [
        SearchHit(row.document_id, i, float(row.score))
        for i, row in enumerate(order.itertuples(), 1)
    ]


def _load_rankers(train_manifest: dict):
    selected = train_manifest["selected_loss"]
    output = {}
    for row in train_manifest["models"]:
        if row["loss"] != selected:
            continue
        file = ROOT / row["model_path"]
        if sha256(file) != row["model_sha256"]:
            raise ValueError("Ranker model checksum mismatch")
        model = CatBoostRanker()
        model.load_model(str(file))
        output[row["variant"]] = model
    if set(output) != {"text_retrieval", "all_retrieval_no_pair_math", "with_math"}:
        raise ValueError("Missing selected rankers")
    return output


def _bootstrap(
    per_query: pd.DataFrame, first: str, second: str, metric: str, repeats: int = 10000
) -> tuple[float, float, float]:
    pivot = per_query.pivot(index="query_id", columns="system", values=metric)
    difference = (pivot[first] - pivot[second]).to_numpy(dtype=float)
    rng = np.random.default_rng(20261226)
    indices = rng.integers(0, len(difference), size=(repeats, len(difference)))
    low, high = np.percentile(difference[indices].mean(axis=1), [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def main():
    config = load_config()
    train_manifest = json.loads(
        (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
    )
    if train_manifest["source_manifest_sha256"] != sha256(
        path(config, "ranking_data") / "manifest.json"
    ):
        raise ValueError("Ranker training input changed")
    rankers = _load_rankers(train_manifest)
    output = path(config, "ranking_data")
    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    all_results, all_query, all_coverage, all_examples, all_predictions = (
        [],
        [],
        [],
        [],
        [],
    )
    all_by_support = []
    dataset_manifests = {}
    for dataset_id, key in (
        ("original_120", "original_dev"),
        ("supplemental_80", "supplemental_dev"),
    ):
        folder = path(config, key)
        corpus, queries, qrels = load_verified_dev(folder)
        feature_frame, pool_frame, timing, build = make_feature_rows(
            config, corpus, queries
        )
        feature_frame.to_parquet(output / f"{dataset_id}_features.parquet", index=False)
        pool_frame.to_parquet(output / f"{dataset_id}_candidates.parquet", index=False)
        text_by_doc = {doc.doc_id: doc.text for doc in corpus}
        timing_by_id = {row["query_id"]: row for row in timing}
        query_rows, predictions = [], []
        for query in queries:
            qid = query["query_id"]
            group = feature_frame[feature_frame.query_id == qid].copy()
            timing_row = timing_by_id[qid]
            results = {
                name: [SearchHit(*hit) for hit in hits]
                for name, hits in timing_row["source_results"].items()
            }
            supported = canonical_signature(parse_problem(query["text"])) is not None
            systems = {name: hits for name, hits in results.items()}
            per_system_latency = dict(timing_row["source_ms"])
            for name, sources in FUSIONS.items():
                start = time.perf_counter_ns()
                combined = fuse(
                    {source: results[source] for source in sources},
                    rrf_k=config["candidate"]["rrf_k"],
                    budget=config["candidate"]["budget"],
                )
                if name == "rrf_frozen_fixed_pool":
                    allowed = set(group.document_id)
                    combined = [item for item in combined if item.doc_id in allowed]
                systems[name] = [
                    SearchHit(item.doc_id, rank, item.rrf_score)
                    for rank, item in enumerate(combined, 1)
                ]
                fusion_ms = (time.perf_counter_ns() - start) / 1e6
                per_system_latency[name] = (
                    sum(timing_row["source_ms"][source] for source in sources)
                    + fusion_ms
                )
            oracle = len(set(group.document_id) & set(qrels[qid])) / len(qrels[qid])
            all_coverage.append(
                {
                    "dataset_id": dataset_id,
                    "query_id": qid,
                    "source": "fixed_pool",
                    "source_k": config["candidate"]["source_k"],
                    "oracle_recall": oracle,
                    "pool_size": len(group),
                }
            )
            for k in config["candidate"]["coverage_k"]:
                names = ("math_bm25", "e5_c", "symbolic")
                union = {hit.doc_id for name in names for hit in results[name][:k]}
                all_coverage.append(
                    {
                        "dataset_id": dataset_id,
                        "query_id": qid,
                        "source": "union_3",
                        "source_k": k,
                        "oracle_recall": len(union & set(qrels[qid])) / len(qrels[qid]),
                        "pool_size": len(union),
                    }
                )
                for name in names:
                    ids = {hit.doc_id for hit in results[name][:k]}
                    all_coverage.append(
                        {
                            "dataset_id": dataset_id,
                            "query_id": qid,
                            "source": name,
                            "source_k": k,
                            "oracle_recall": len(ids & set(qrels[qid]))
                            / len(qrels[qid]),
                            "pool_size": len(ids),
                        }
                    )
            for variant, name, features in (
                ("text_retrieval", "ranker_text", BASE_FEATURES),
                (
                    "all_retrieval_no_pair_math",
                    "ranker_all_retrieval",
                    ALL_RETRIEVAL_TEXT_FEATURES,
                ),
                ("with_math", "ranker_math", ALL_FEATURES),
            ):
                start = time.perf_counter_ns()
                scores = np.asarray(
                    rankers[variant].predict(group.loc[:, features]), dtype=float
                )
                rerank_ms = (time.perf_counter_ns() - start) / 1e6
                systems[name] = _rank_scores(group, scores)
                per_system_latency[name] = (
                    timing_row["retrieval_ms"] + timing_row["feature_ms"] + rerank_ms
                )
                if variant == "with_math":
                    priority = np.asarray(
                        [
                            float(
                                whole_task_proven(
                                    query["text"],
                                    text_by_doc[row.document_id],
                                    equivalent=bool(row.equivalent_proven),
                                    parser_coverage=row.parser_coverage,
                                )
                            )
                            for row in group.itertuples()
                        ],
                        dtype=float,
                    )
                    systems["full_hybrid"] = _rank_scores(
                        group, scores, priority=priority
                    )
                    per_system_latency["full_hybrid"] = per_system_latency[name]
            for system, hits in systems.items():
                metrics = query_metrics(hits, qrels[qid])
                row = {
                    "dataset_id": dataset_id,
                    "query_id": qid,
                    "task_kind": query["task_kind"],
                    "supported": supported,
                    "system": system,
                    "oracle_recall": oracle,
                    "latency_ms": per_system_latency[system],
                    "feature_ms": timing_row["feature_ms"]
                    if system.startswith("ranker") or system == "full_hybrid"
                    else 0.0,
                    "rerank_ms": max(
                        0.0,
                        per_system_latency[system]
                        - timing_row["retrieval_ms"]
                        - timing_row["feature_ms"],
                    )
                    if system.startswith("ranker") or system == "full_hybrid"
                    else 0.0,
                    **metrics,
                }
                query_rows.append(row)
                predictions.append(
                    {
                        "dataset_id": dataset_id,
                        "query_id": qid,
                        "system": system,
                        "hits": [hit.doc_id for hit in hits[:10]],
                    }
                )
            if len(all_examples) < 40:
                ranked = {
                    name: [x.doc_id for x in hits[:3]] for name, hits in systems.items()
                }
                if ranked["math_bm25"] != ranked["full_hybrid"]:
                    all_examples.append(
                        {
                            "dataset_id": dataset_id,
                            "query_id": qid,
                            "query": query["text"],
                            "gold": [text_by_doc[x] for x in qrels[qid]],
                            "bm25_top": [text_by_doc[x] for x in ranked["math_bm25"]],
                            "full_top": [text_by_doc[x] for x in ranked["full_hybrid"]],
                        }
                    )
        per_query = pd.DataFrame(query_rows)
        all_query.append(per_query)
        all_predictions.extend(predictions)
        for system, group in per_query.groupby("system"):
            summary = macro_average(group.to_dict("records"))
            all_results.append(
                {
                    "dataset_id": dataset_id,
                    "system": system,
                    **summary,
                    "oracle_recall": float(group.oracle_recall.mean()),
                    "latency_p50_ms": float(group.latency_ms.quantile(0.5)),
                    "latency_p95_ms": float(group.latency_ms.quantile(0.95)),
                    "feature_p50_ms": float(group.feature_ms.quantile(0.5)),
                    "rerank_p50_ms": float(group.rerank_ms.quantile(0.5)),
                    "build_seconds": float(sum(build.values())),
                    "queries": len(queries),
                    "documents": len(corpus),
                }
            )
        for (supported, system), group in per_query.groupby(["supported", "system"]):
            all_by_support.append(
                {
                    "dataset_id": dataset_id,
                    "supported": supported,
                    "system": system,
                    "queries": group.query_id.nunique(),
                    "mrr@10": group["mrr@10"].mean(),
                    "hit@1": group["hit@1"].mean(),
                    "recall@100": group["recall@100"].mean(),
                }
            )
        dataset_manifests[dataset_id] = {
            "dev_manifest_sha256": sha256(folder / "manifest.json"),
            "features_sha256": sha256(output / f"{dataset_id}_features.parquet"),
            "candidates_sha256": sha256(output / f"{dataset_id}_candidates.parquet"),
            "build_seconds_by_retriever": build,
        }
        print(f"evaluated {dataset_id}: {len(queries)} queries", flush=True)
    result = pd.DataFrame(all_results).sort_values(["dataset_id", "system"])
    per_query = pd.concat(all_query, ignore_index=True)
    coverage = pd.DataFrame(all_coverage)
    result.to_csv(ROOT / "reports/hybrid_results.csv", index=False)
    per_query.to_csv(ROOT / "reports/hybrid_per_query.csv", index=False)
    coverage.to_csv(ROOT / "reports/hybrid_coverage.csv", index=False)
    pd.DataFrame(all_by_support).to_csv(
        ROOT / "reports/hybrid_by_support.csv", index=False
    )
    (ROOT / "reports/hybrid_examples.json").write_text(
        json.dumps(all_examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (ROOT / "reports/hybrid_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for row in all_predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    focus = [
        "math_bm25",
        "e5_c",
        "symbolic",
        "rrf_all",
        "ranker_text",
        "ranker_all_retrieval",
        "ranker_math",
        "full_hybrid",
    ]
    result[result.system.isin(focus)].to_csv(
        ROOT / "reports/ablation_results.csv", index=False
    )
    intervals = []
    for dataset_id, group in per_query.groupby("dataset_id"):
        for first, second, metric in (
            ("ranker_math", "ranker_all_retrieval", "mrr@10"),
            ("ranker_math", "ranker_all_retrieval", "hit@1"),
            ("ranker_math", "ranker_text", "mrr@10"),
            ("full_hybrid", "symbolic", "mrr@10"),
            ("full_hybrid", "symbolic", "recall@10"),
        ):
            delta, low, high = _bootstrap(group, first, second, metric)
            intervals.append(
                {
                    "dataset_id": dataset_id,
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "difference": delta,
                    "ci95_low": low,
                    "ci95_high": high,
                    "repeats": 10000,
                }
            )
    pd.DataFrame(intervals).to_csv(ROOT / "reports/hybrid_bootstrap.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ("mrr@10", "recall@100")):
        result[result.system.isin(focus)].pivot(
            index="system", columns="dataset_id", values=metric
        ).plot.bar(ax=ax)
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "61_hybrid_quality.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    result[result.system.isin(focus)].pivot(
        index="system", columns="dataset_id", values="latency_p95_ms"
    ).plot.bar(ax=ax)
    ax.set_ylabel("P95 latency (ms)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "62_hybrid_latency.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    coverage[coverage.source == "union_3"].groupby(
        ["dataset_id", "source_k"]
    ).oracle_recall.mean().unstack(0).plot(marker="o", ax=ax)
    ax.set_ylabel("Oracle recall")
    ax.set_xlabel("Per-source K")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "63_candidate_coverage.png", dpi=150)
    plt.close(fig)
    importance = next(
        x
        for x in train_manifest["models"]
        if x["loss"] == train_manifest["selected_loss"] and x["variant"] == "with_math"
    )["feature_importance"]
    top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([x[0] for x in reversed(top)], [x[1] for x in reversed(top)])
    ax.set_xlabel("CatBoost feature importance")
    fig.tight_layout()
    fig.savefig(figures / "64_ranker_features.png", dpi=150)
    plt.close(fig)
    output_manifest = {
        "seed": config["seed"],
        "config_sha256": sha256(ROOT / "configs/ranking.yaml"),
        "ranker_train_manifest_sha256": sha256(
            ROOT / "reports/ranking_train_manifest.json"
        ),
        "datasets": dataset_manifests,
        "outputs": {
            file.name: sha256(file)
            for file in list(ROOT.glob("reports/hybrid_*.csv"))
            + [
                ROOT / "reports/hybrid_predictions.jsonl",
                ROOT / "reports/hybrid_examples.json",
            ]
        },
        "figures": {file.name: sha256(file) for file in figures.glob("6*_*.png")},
    }
    (ROOT / "reports/hybrid_manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        result[
            ["dataset_id", "system", "hit@1", "recall@10", "recall@100", "mrr@10"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
