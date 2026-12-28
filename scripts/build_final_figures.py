"""Build Stage 9 figures and deterministic error examples after sealed evaluation."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analyze_final_results import load_qrels
from src.evaluation.final_freeze import verify_freeze
from src.evaluation.final_runner import FinalRunner, load_config, load_official_texts
from src.preprocessing.math_parser import parse_problem

FIGURES = ROOT / "reports/figures"
FIGURES.mkdir(parents=True, exist_ok=True)
FOCUS = ("math_bm25_notation", "e5_c", "symbolic", "rrf_all", "full_hybrid")


def _save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=165, bbox_inches="tight")
    plt.close()


def _plot_aggregate(results: pd.DataFrame, ablation: pd.DataFrame) -> None:
    order = [
        "tfidf_word",
        "bm25",
        "math_bm25_notation",
        "frozen_e5",
        "e5_a",
        "e5_b",
        "e5_c",
        "symbolic",
        "rrf_all",
        "full_hybrid",
    ]
    pivot = (
        results[
            results.system.isin(order) & results.tier.isin(("easy", "medium", "hard"))
        ]
        .pivot(index="system", columns="tier", values="recall@10")
        .reindex(order)[["easy", "medium", "hard"]]
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(
        pivot.to_numpy(),
        cmap="viridis",
        vmin=0,
        vmax=max(0.01, np.nanmax(pivot.to_numpy())),
    )
    ax.set_xticks(range(3), pivot.columns)
    ax.set_yticks(range(len(order)), order)
    ax.set_title("Official Recall@10 by relevance tier")
    for row in range(len(order)):
        for col in range(3):
            value = pivot.iloc[row, col]
            ax.text(
                col,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="white" if value < 0.45 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=ax, label="Recall@10")
    _save("final_quality_heatmap.png")

    hard = results[results.tier == "hard"].set_index("system")
    fig, ax = plt.subplots(figsize=(10, 5))
    chosen = [name for name in results.system.unique() if name in hard.index]
    x = np.arange(len(chosen))
    ax.bar(x - 0.2, hard.loc[chosen, "recall@1"], width=0.2, label="R@1")
    ax.bar(x, hard.loc[chosen, "recall@10"], width=0.2, label="R@10")
    ax.bar(x + 0.2, hard.loc[chosen, "mrr@10"], width=0.2, label="MRR@10")
    ax.set_xticks(x, chosen, rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Hard tier: all frozen systems")
    ax.legend()
    _save("final_hard_quality.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in hard.iterrows():
        latency = row["latency_p95_ms"]
        if pd.notna(latency) and latency > 0:
            ax.scatter(latency, row["recall@10"], s=40)
            ax.annotate(
                row.name,
                (latency, row["recall@10"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xscale("log")
    ax.set_xlabel("Sequential P95 latency, ms (log scale)")
    ax.set_ylabel("Hard Recall@10")
    ax.set_title("Quality and measured latency")
    _save("final_quality_latency.png")

    forest = ablation[
        (ablation.tier == "hard") & (ablation.metric == "recall@10")
    ].copy()
    forest = forest.sort_values("difference")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(forest))))
    y = np.arange(len(forest))
    ax.errorbar(
        forest.difference,
        y,
        xerr=[
            forest.difference - forest.ci95_low,
            forest.ci95_high - forest.difference,
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(0.01, color="gray", linestyle="--", linewidth=0.8)
    ax.set_yticks(
        y, [f"{a} − {b}" for a, b in zip(forest.treatment, forest.control)], fontsize=8
    )
    ax.set_xlabel("Paired Δ hard Recall@10; 95% query bootstrap CI")
    ax.set_title("Frozen ablations (same 15,000 queries)")
    _save("final_ablation_ci.png")


def _status(text: str) -> str:
    parsed = parse_problem(text)
    if not parsed.formulas:
        return "none_supported"
    count = sum(item.status == "parsed" for item in parsed.formulas)
    if count == len(parsed.formulas):
        return "fully_parsed"
    return "partly_parsed" if count else "none_supported"


def _groups(queries: list, per_query: pd.DataFrame) -> pd.DataFrame:
    metadata = pd.DataFrame(
        {
            "query_id": [row.doc_id for row in queries],
            "length_chars": [len(row.text) for row in queries],
            "parser_status": [_status(row.text) for row in queries],
        }
    )
    metadata["length_quartile"] = pd.qcut(
        metadata.length_chars.rank(method="first"),
        4,
        labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"],
    )
    text_map = {row.doc_id: row.text for row in queries}
    proxies = {
        "equation": r"=",
        "inequality": r"[<>≤≥]|\\(?:leq|geq|le|ge|lt|gt)\b",
        "congruence": r"\\(?:equiv|pmod|mod)\b|\bcongruen",
        "fraction": r"\\(?:d?frac)\b",
        "power_or_root": r"\^|\\sqrt\b",
        "sum_or_product": r"\\(?:sum|prod)\b",
        "geometry_terms": r"\b(?:triangle|angle|circle|polygon)\b|треуголь|окруж|\bугол\b",
        "counting_terms": r"\b(?:ways|how many|number of|choose)\b|\\binom\b|сколькими",
    }
    for label, pattern in proxies.items():
        expression = re.compile(pattern, re.IGNORECASE)
        metadata[label] = metadata.query_id.map(
            lambda qid: bool(expression.search(text_map[qid]))
        )
    metadata.to_csv(ROOT / "reports/final_query_metadata.csv", index=False)
    subset = per_query[(per_query.tier == "hard") & per_query.system.isin(FOCUS)]
    joined = subset.merge(metadata, on="query_id", validate="many_to_one")
    grouped = []
    for dimension in ("length_quartile", "parser_status"):
        for (system, label), frame in joined.groupby(
            ["system", dimension], observed=True
        ):
            grouped.append(
                {
                    "dimension": dimension,
                    "group": str(label),
                    "system": system,
                    "queries": len(frame),
                    "recall@10": frame["recall@10"].mean(),
                    "mrr@10": frame["mrr@10"].mean(),
                }
            )
    for label in proxies:
        for (system, value), frame in joined.groupby(["system", label]):
            if value:
                grouped.append(
                    {
                        "dimension": "construction_proxy",
                        "group": label,
                        "system": system,
                        "queries": len(frame),
                        "recall@10": frame["recall@10"].mean(),
                        "mrr@10": frame["mrr@10"].mean(),
                    }
                )
    group_frame = pd.DataFrame(grouped)
    group_frame.to_csv(ROOT / "reports/final_error_groups.csv", index=False)
    for dimension, file, title in (
        ("length_quartile", "final_by_length.png", "Hard Recall@10 by query length"),
        (
            "parser_status",
            "final_by_parser_status.png",
            "Hard Recall@10 by parser coverage",
        ),
    ):
        data = group_frame[group_frame.dimension == dimension]
        order = (
            ["Q1 shortest", "Q2", "Q3", "Q4 longest"]
            if dimension == "length_quartile"
            else ["fully_parsed", "partly_parsed", "none_supported"]
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in FOCUS:
            part = data[data.system == name].set_index("group").reindex(order)
            ax.plot(order, part["recall@10"], marker="o", label=name)
        ax.set_ylabel("Recall@10")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", labelrotation=15)
        _save(file)
    construction = group_frame[
        (group_frame.dimension == "construction_proxy")
        & group_frame.system.isin(("e5_c", "full_hybrid"))
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = list(proxies)
    x = np.arange(len(labels))
    for offset, name in ((-0.17, "e5_c"), (0.17, "full_hybrid")):
        part = (
            construction[construction.system == name].set_index("group").reindex(labels)
        )
        ax.bar(x + offset, part["recall@10"], width=0.34, label=name)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Hard Recall@10")
    ax.set_title("Overlapping lexical construction proxies")
    ax.legend()
    _save("final_by_construction.png")
    return metadata


def _rankings(
    runner: FinalRunner, names: tuple[str, ...], selected: set[str]
) -> dict[str, dict[str, list[str]]]:
    all_results = {}
    for name in names:
        store = runner.store(name)
        all_results[name] = {}
        for start, end in store.spans():
            frame = store.read(start, end)
            all_results[name].update(
                (qid, list(ids))
                for qid, ids in zip(frame.query_id, frame.doc_ids)
                if qid in selected
            )
    return all_results


def _examples(
    runner: FinalRunner,
    per_query: pd.DataFrame,
    gold: dict,
    corpus: list,
    queries: list,
) -> pd.DataFrame:
    hard = per_query[per_query.tier == "hard"].pivot(
        index="query_id", columns="system", values="recall@10"
    )
    tests = {
        "sparse_rescues_dense": (hard.math_bm25_notation == 1) & (hard.e5_c == 0),
        "dense_rescues_sparse": (hard.e5_c == 1) & (hard.math_bm25_notation == 0),
        "symbolic_rescues_both": (hard.symbolic == 1)
        & (hard.e5_c == 0)
        & (hard.math_bm25_notation == 0),
        "hybrid_loses_to_component": (hard.full_hybrid == 0)
        & ((hard.e5_c == 1) | (hard.symbolic == 1) | (hard.math_bm25_notation == 1)),
        "reranker_improves_rrf": (hard.full_hybrid == 1) & (hard.rrf_all == 0),
        "reranker_hurts_rrf": (hard.full_hybrid == 0) & (hard.rrf_all == 1),
    }
    count = {name: int(mask.sum()) for name, mask in tests.items()}
    near_miss_examples = []
    near_miss_count = 0
    for start, end in runner.store("full_hybrid").spans():
        frame = runner.store("full_hybrid").read(start, end)
        for item in frame.itertuples():
            if (
                item.doc_ids[0].startswith(item.query_id + "::nm::")
                and gold["hard"][item.query_id] not in item.doc_ids[:10]
            ):
                near_miss_count += 1
                if len(near_miss_examples) < 2:
                    near_miss_examples.append(item.query_id)
    count["hybrid_near_miss_top1_and_hard_miss"] = near_miss_count
    (ROOT / "reports/final_error_case_counts.json").write_text(
        json.dumps(count, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    selected = {name: list(mask[mask].index[:2]) for name, mask in tests.items()}
    selected["hybrid_near_miss_top1_and_hard_miss"] = near_miss_examples
    query_text = {row.doc_id: row.text for row in queries}
    document_text = {row.doc_id: row.text for row in corpus}
    needed = set(qid for ids in selected.values() for qid in ids)
    rankings = _rankings(runner, FOCUS, needed) if needed else {}
    rows = []
    for category, ids in selected.items():
        for qid in ids:
            item = {
                "category": category,
                "query_id": qid,
                "query_text": query_text[qid][:900],
                "hard_gold_id": gold["hard"][qid],
                "hard_gold_text": document_text[gold["hard"][qid]][:900],
            }
            for name in FOCUS:
                hits = rankings[name][qid]
                item[f"{name}_hard_rank"] = (
                    hits.index(gold["hard"][qid]) + 1
                    if gold["hard"][qid] in hits
                    else 0
                )
                item[f"{name}_top1_id"] = hits[0]
                item[f"{name}_top1_text"] = document_text[hits[0]][:900]
            rows.append(item)
    examples = pd.DataFrame(rows)
    examples.to_csv(ROOT / "reports/final_error_examples.csv", index=False)
    return examples


def _near_misses(
    runner: FinalRunner, results: pd.DataFrame, gold: dict
) -> pd.DataFrame:
    """Use public ID structure for post-hoc diagnostics, never for retrieval."""
    rows = []
    hard = results[results.tier == "hard"].set_index("system")
    for name in runner.config["retrieval"]["systems"]:
        n = top1 = top10 = missed = missed_near_miss = other_equivalent_top1 = 0
        for start, end in runner.store(name).spans():
            frame = runner.store(name).read(start, end)
            for item in frame.itertuples():
                n += 1
                prefix = item.query_id + "::nm::"
                first = item.doc_ids[0].startswith(prefix)
                within = any(doc_id.startswith(prefix) for doc_id in item.doc_ids[:10])
                top1 += first
                top10 += within
                other_equivalent_top1 += item.doc_ids[0] in {
                    gold["easy"][item.query_id],
                    gold["medium"][item.query_id],
                }
                hard_error = gold["hard"][item.query_id] not in item.doc_ids[:10]
                missed += hard_error
                missed_near_miss += hard_error and within
        rows.append(
            {
                "system": name,
                "queries": n,
                "same_family_near_miss_top1": top1,
                "same_family_near_miss_top10": top10,
                "other_known_equivalent_top1": other_equivalent_top1,
                "hard_misses": missed,
                "hard_misses_with_near_miss_top10": missed_near_miss,
                "top1_near_miss_rate": top1 / n,
                "hard_recall@10": hard.loc[name, "recall@10"],
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "reports/final_near_miss.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in frame.iterrows():
        ax.scatter(row["top1_near_miss_rate"], row["hard_recall@10"], s=35)
        ax.annotate(
            row["system"],
            (row["top1_near_miss_rate"], row["hard_recall@10"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xlabel("Same-family generated near miss at rank 1 / queries")
    ax.set_ylabel("Hard Recall@10")
    ax.set_title("Generated near misses in frozen rankings")
    _save("final_near_misses.png")
    return frame


def _ranking_differences(runner: FinalRunner) -> pd.DataFrame:
    pairs = (
        ("ranker_math", "full_hybrid"),
        ("math_bm25_raw", "math_bm25_notation"),
        ("e5_b", "e5_c"),
    )
    rows = []
    for left, right in pairs:
        counts = {
            "queries": 0,
            "different_top100": 0,
            "different_top10": 0,
            "different_top1": 0,
        }
        left_store, right_store = runner.store(left), runner.store(right)
        for start, end in left_store.spans():
            a, b = left_store.read(start, end), right_store.read(start, end)
            if a.query_id.tolist() != b.query_id.tolist():
                raise ValueError("Ranking comparison query order differs")
            for x, y in zip(a.doc_ids, b.doc_ids):
                counts["queries"] += 1
                counts["different_top100"] += list(x) != list(y)
                counts["different_top10"] += list(x[:10]) != list(y[:10])
                counts["different_top1"] += x[0] != y[0]
        rows.append({"left": left, "right": right, **counts})
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "reports/final_ranking_differences.csv", index=False)
    return frame


def main() -> None:
    if not (ROOT / "reports/final_metrics_manifest.json").exists():
        raise FileNotFoundError("Sealed official evaluation is required first")
    frozen = verify_freeze(check_raw=True)
    config = load_config()
    results = pd.read_csv(ROOT / "reports/final_results.csv")
    ablation = pd.read_csv(ROOT / "reports/final_ablation.csv")
    _plot_aggregate(results, ablation)
    corpus, queries = load_official_texts(config)
    runner = FinalRunner(
        config,
        corpus,
        queries,
        ROOT / config["output"]["folder"] / "official",
        frozen["freeze_id"],
    )
    per_query = pd.concat(
        [
            pd.read_parquet(ROOT / "reports/final_per_query" / f"{name}.parquet")
            for name in FOCUS
        ],
        ignore_index=True,
    )
    _groups(queries, per_query)
    gold = load_qrels(config, set(runner.query_ids), set(runner.corpus_ids))
    examples = _examples(runner, per_query, gold, corpus, queries)
    _near_misses(runner, results, gold)
    _ranking_differences(runner)
    print(f"Created Stage 9 figures, groups and {len(examples)} deterministic examples")


if __name__ == "__main__":
    main()
