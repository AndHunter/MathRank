"""Publication figures from immutable Stage 8/9 result tables."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
INK = "#17202a"
TEAL = "#116b63"
BLUE = "#497eaa"
ORANGE = "#cd8752"
PALE = "#eff3f3"


def rows(path: str) -> list[dict]:
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(name: str, fig: plt.Figure) -> None:
    fig.savefig(OUT / name, dpi=190, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main() -> None:
    setup()
    final = rows("reports/final_results.csv")
    lookup = {(row["system"], row["tier"]): row for row in final}
    names = {
        "tfidf_word": "Word TF-IDF",
        "bm25": "BM25",
        "math_bm25_notation": "Math BM25",
        "frozen_e5": "Frozen E5",
        "e5_a": "E5-A random",
        "e5_b": "E5-B hard",
        "e5_c": "E5-C mixed",
        "symbolic": "Symbolic",
        "rrf_all": "RRF fusion",
        "full_hybrid": "Full hybrid",
    }

    # Same 15,000 queries, independently scored against three released qrel tiers.
    systems = [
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
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    x = np.arange(len(systems))
    for offset, tier, color in [
        (-0.25, "easy", "#9ebec5"),
        (0, "medium", BLUE),
        (0.25, "hard", TEAL),
    ]:
        vals = [100 * float(lookup[(system, tier)]["recall@10"]) for system in systems]
        ax.bar(x + offset, vals, width=0.23, label=tier.title(), color=color)
    ax.set_xticks(x, [names[s] for s in systems], rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Official Recall@10 (%)")
    ax.set_title(
        "One ranking, three relevance tiers", loc="left", weight="bold", pad=15
    )
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", color=PALE)
    ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=0.28)
    save("official_tiers.png", fig)

    # Frozen and three trained E5 encoders, only official scores.
    e5 = ["frozen_e5", "e5_a", "e5_b", "e5_c"]
    fig, (ax, hard_ax) = plt.subplots(
        1, 2, figsize=(10.5, 4.7), gridspec_kw={"width_ratios": [2, 1]}
    )
    x = np.arange(3)
    colors = ["#8ba5b7", TEAL, ORANGE, "#905f83"]
    for i, system in enumerate(e5):
        vals = [
            100 * float(lookup[(system, tier)]["recall@10"])
            for tier in ("easy", "medium", "hard")
        ]
        ax.plot(
            x,
            vals,
            marker="o",
            linewidth=2.2,
            markersize=6,
            label=names[system],
            color=colors[i],
        )
    ax.set_xticks(x, ["Easy", "Medium", "Hard"])
    ax.set_ylabel("Official Recall@10 (%)")
    ax.set_title("All relevance tiers", loc="left", weight="bold", pad=16)
    ax.set_ylim(0, 90)
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", color=PALE)
    hard_values = [100 * float(lookup[(system, "hard")]["recall@10"]) for system in e5]
    bars = hard_ax.barh(range(4), hard_values, color=colors)
    hard_ax.set_yticks(range(4), [names[system] for system in e5])
    hard_ax.invert_yaxis()
    hard_ax.set_xlim(0, 5)
    hard_ax.set_xlabel("Hard Recall@10 (%)")
    hard_ax.set_title("Hard tier detail", loc="left", weight="bold", pad=16)
    hard_ax.grid(axis="x", color=PALE)
    hard_ax.set_axisbelow(True)
    for bar, value in zip(bars, hard_values, strict=True):
        hard_ax.text(
            value + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            fontsize=9,
        )
    fig.suptitle(
        "Fine-tuning did not solve hard transfer", x=0.07, ha="left", weight="bold"
    )
    fig.subplots_adjust(top=0.78, wspace=0.55)
    save("e5_encoders.png", fig)

    # Contrast across datasets. The discontinuity is descriptive, not a paired estimate.
    dev = rows("reports/hybrid_results.csv")
    dev_lookup = {(row["dataset_id"], row["system"]): row for row in dev}
    dev_systems = ["symbolic", "full_hybrid", "math_bm25"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for i, (axis, tier) in enumerate(zip(axes, ("original_120", "hard"), strict=True)):
        values = [
            100 * float(dev_lookup[(tier, system)]["recall@10"])
            if i == 0
            else 100
            * float(
                lookup[
                    ("math_bm25_notation" if system == "math_bm25" else system, tier)
                ]["recall@10"]
            )
            for system in dev_systems
        ]
        bars = axis.bar(np.arange(3), values, color=[BLUE, ORANGE, TEAL], width=0.58)
        axis.set_xticks(np.arange(3), ["Symbolic", "Hybrid", "Math BM25"], rotation=15)
        axis.set_title(
            "Controlled dev · 120 queries / 360 docs"
            if i == 0
            else "Official hard · 15,000 queries / 117,088 docs",
            fontsize=10,
        )
        axis.set_ylim(0, 110)
        axis.grid(axis="y", color=PALE)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.5,
                f"{value:.1f}%",
                ha="center",
                fontsize=9,
            )
    axes[0].set_ylabel("Recall@10 (%)")
    fig.suptitle(
        "Controlled dev performance did not transfer to the official benchmark",
        x=0.04,
        ha="left",
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.26, top=0.78)
    fig.text(
        0.04,
        0.02,
        "Different corpora and relevance labels; panels are descriptive, not a paired effect estimate.",
        fontsize=9,
        color="#60707f",
    )
    save("dev_vs_official.png", fig)

    ablation = rows("reports/final_ablation.csv")
    wanted = [
        ("H1", "math_bm25_variables", "math_bm25_raw"),
        ("H2_B_vs_A", "e5_b", "e5_a"),
        ("H4_vs_symbolic", "full_hybrid", "symbolic"),
        ("MathBM25_vs_BM25", "math_bm25_notation", "bm25"),
    ]
    selected = []
    for _, treatment, control in wanted:
        found = [
            row
            for row in ablation
            if row["tier"] == "hard"
            and row["metric"] == "recall@10"
            and row["treatment"] == treatment
            and row["control"] == control
        ]
        if len(found) != 1:
            raise ValueError(f"Missing unique ablation: {treatment} vs {control}")
        selected.append(found[0])
    labels = [
        "Variable canonicalization vs raw",
        "Hard negatives vs random",
        "Hybrid vs symbolic",
        "Math BM25 vs BM25",
    ]
    y = np.arange(len(selected))
    center = np.array([100 * float(row["difference"]) for row in selected])
    low = np.array([100 * float(row["ci95_low"]) for row in selected])
    high = np.array([100 * float(row["ci95_high"]) for row in selected])
    fig, ax = plt.subplots(figsize=(9.7, 4.1))
    ax.errorbar(
        center,
        y,
        xerr=[center - low, high - center],
        fmt="o",
        capsize=4,
        color=TEAL,
        ecolor=INK,
        markersize=7,
    )
    ax.axvline(0, color="#88969d", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(-5, 10.5)
    ax.set_xlabel("Paired difference in official hard Recall@10 (percentage points)")
    ax.set_title(
        "Ablation: 95% paired bootstrap intervals", loc="left", weight="bold", pad=14
    )
    ax.grid(axis="x", color=PALE)
    ax.set_axisbelow(True)
    save("ablation.png", fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.5))
    for system in systems:
        row = lookup[(system, "hard")]
        quality = 100 * float(row["recall@10"])
        latency = float(row["latency_p95_ms"])
        ax.scatter(
            latency,
            quality,
            s=90 if system in ("math_bm25_notation", "full_hybrid") else 50,
            color=TEAL
            if system == "math_bm25_notation"
            else ORANGE
            if system == "full_hybrid"
            else BLUE,
            zorder=3,
        )
        if system not in ("frozen_e5", "e5_a", "e5_b", "e5_c"):
            ax.annotate(
                names[system],
                (latency, quality),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
            )
    ax.text(61, 1.15, "E5 family (4 models)", fontsize=8, color="#60707f")
    ax.set_xscale("log")
    ax.set_xlim(5, 700)
    ax.set_ylim(0, 24)
    ax.set_xlabel("Official benchmark P95 query latency (ms, log scale)")
    ax.set_ylabel("Official hard Recall@10 (%)")
    ax.set_title("Quality–latency trade-off", loc="left", weight="bold", pad=14)
    ax.grid(color=PALE)
    ax.set_axisbelow(True)
    save("quality_latency.png", fig)

    cases = rows("reports/final_error_examples.csv")
    categories = [
        "sparse_rescues_dense",
        "dense_rescues_sparse",
        "symbolic_rescues_both",
        "reranker_hurts_rrf",
    ]
    cases = [
        next(row for row in cases if row["category"] == category)
        for category in categories
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    methods = [
        ("math_bm25_notation_hard_rank", "Math BM25"),
        ("e5_c_hard_rank", "E5-C"),
        ("symbolic_hard_rank", "Symbolic"),
        ("full_hybrid_hard_rank", "Hybrid"),
    ]
    for ax, row in zip(axes.flat, cases, strict=True):
        positions = [int(row[key]) for key, _ in methods]
        visible = [position if position > 0 else 101 for position in positions]
        bars = ax.barh(
            [label for _, label in methods],
            visible,
            color=[TEAL, BLUE, "#7b9baf", ORANGE],
        )
        ax.set_xlim(0, 115)
        ax.invert_yaxis()
        ax.set_title(
            f"{row['query_id']} · {row['category'].replace('_', ' ')}",
            loc="left",
            fontsize=10,
            weight="bold",
        )
        for bar, position in zip(bars, positions, strict=True):
            ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                str(position) if position > 0 else ">100",
                va="center",
                fontsize=8,
            )
        ax.grid(axis="x", color=PALE)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Real query examples: rank of the published hard gold document",
        x=0.06,
        ha="left",
        weight="bold",
    )
    fig.text(
        0.06,
        0.01,
        "Rank 0 in source table means absent from top 100; shown as >100. Other valid equivalents may be unlabelled.",
        fontsize=9,
        color="#60707f",
    )
    save("retrieval_cases.png", fig)


if __name__ == "__main__":
    main()
