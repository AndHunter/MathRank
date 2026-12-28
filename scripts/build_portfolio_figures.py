"""Build Stage 12 figures solely from saved, immutable experiment tables."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets"


def read(name: str) -> list[dict[str, str]]:
    with (ROOT / "reports" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(name: str, fig: plt.Figure) -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e4e9ec",
            "axes.axisbelow": True,
        }
    )
    results = read("final_results.csv")
    lookup = {(row["system"], row["tier"]): row for row in results}
    systems = list(dict.fromkeys(row["system"] for row in results))
    y = np.arange(len(systems))
    colors = {"easy": "#a4bfca", "medium": "#508aab", "hard": "#146b68"}
    fig, ax = plt.subplots(figsize=(11, 8))
    for offset, tier in ((-0.25, "easy"), (0, "medium"), (0.25, "hard")):
        values = [100 * float(lookup[(name, tier)]["recall@10"]) for name in systems]
        ax.barh(y + offset, values, height=0.23, color=colors[tier], label=tier.title())
    ax.set_yticks(y, [name.replace("_", " ") for name in systems])
    ax.invert_yaxis()
    ax.set_xlabel("Recall@10 (%)")
    ax.set_title(
        "All 15 frozen systems · 15,000 shared queries · 117,088 documents", loc="left"
    )
    ax.legend(frameon=False, ncol=3)
    save("all_15_recall.png", fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    families = {
        "Sparse": (
            "bm25",
            "math_bm25_raw",
            "math_bm25_notation",
            "math_bm25_variables",
        ),
        "Dense": ("frozen_e5", "e5_a", "e5_b", "e5_c"),
        "Symbolic": ("symbolic",),
        "Fusion/rank": ("rrf_all", "full_hybrid"),
    }
    palette = {
        "Sparse": "#146b68",
        "Dense": "#508aab",
        "Symbolic": "#946eac",
        "Fusion/rank": "#c68052",
    }
    label_offsets = {
        "math_bm25_raw": (6, -15),
        "math_bm25_notation": (6, 8),
        "frozen_e5": (5, 6),
        "e5_b": (-24, -16),
        "e5_c": (4, -10),
    }
    for family, members in families.items():
        x = [float(lookup[(name, "hard")]["latency_p95_ms"]) for name in members]
        z = [100 * float(lookup[(name, "hard")]["recall@10"]) for name in members]
        ax.scatter(x, z, s=60, color=palette[family], label=family)
        for name, xx, zz in zip(members, x, z, strict=True):
            ax.annotate(
                name.replace("_", " "),
                (xx, zz),
                xytext=label_offsets.get(name, (5, 5)),
                textcoords="offset points",
                fontsize=7,
            )
    ax.set_xscale("log")
    ax.set_xlabel("Reported sequential P95 latency (ms, log scale)")
    ax.set_ylabel("Official hard Recall@10 (%)")
    ax.set_title("Quality and compute · same official corpus and query set", loc="left")
    ax.legend(frameon=False)
    fig.text(
        0.11,
        -0.02,
        "Composite pipeline latency is a summed estimate; dense batch throughput is reported separately.",
        fontsize=8,
    )
    save("quality_compute_comparable.png", fig)

    for filename, title, members in (
        (
            "negative_mining.png",
            "Negative strategy · one seed, equal training budget",
            ("frozen_e5", "e5_a", "e5_b", "e5_c"),
        ),
        (
            "notation_normalization.png",
            "Math BM25 notation and variable ablation",
            ("bm25", "math_bm25_raw", "math_bm25_notation", "math_bm25_variables"),
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 4))
        values = [100 * float(lookup[(name, "hard")]["recall@10"]) for name in members]
        bars = ax.bar(
            range(len(members)),
            values,
            color=["#8aa9b9", "#146b68", "#c68052", "#946eac"],
        )
        ax.set_xticks(
            range(len(members)),
            [name.replace("_", " ") for name in members],
            rotation=15,
        )
        ax.set_ylabel("Official hard Recall@10 (%)")
        ax.set_title(title, loc="left")
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.2,
                f"{value:.2f}",
                ha="center",
                fontsize=9,
            )
        save(filename, fig)


if __name__ == "__main__":
    main()
