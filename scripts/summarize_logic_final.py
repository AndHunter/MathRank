"""Descriptive summaries of the frozen Stage 16 result and dev timing repeats."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/logic"
FIGURES = REPORT / "figures"
METHODS = ["BM25", "BM25 + cost proxy", "Symbolic v14", "Strong symbolic"]


def paired_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    """Origin-cluster bootstrap, descriptive only with four SMPT origins."""
    narrow = frame[(frame.budget_ms == 20) & frame.method.isin(METHODS)]
    table = narrow.pivot(index="query_id", columns="method", values="verified_recall")
    origins = narrow.drop_duplicates("query_id").set_index("query_id").origin_family
    origin_names = sorted(origins.unique())
    rng = np.random.default_rng(20270101)
    records = []
    for challenger in METHODS[1:]:
        delta = table[challenger] - table["BM25"]
        cluster_values = {
            name: delta[origins == name].to_numpy() for name in origin_names
        }
        draws = np.empty(10000)
        for index in range(len(draws)):
            sampled = rng.choice(origin_names, size=len(origin_names), replace=True)
            draws[index] = np.concatenate(
                [cluster_values[name] for name in sampled]
            ).mean()
        records.append(
            {
                "budget_ms": 20,
                "challenger": challenger,
                "reference": "BM25",
                "paired_mean_delta": delta.mean(),
                "cluster_bootstrap_low_95": np.quantile(draws, 0.025),
                "cluster_bootstrap_high_95": np.quantile(draws, 0.975),
                "origin_clusters": len(origin_names),
                "scope": "SMPT origins only; descriptive",
            }
        )
    return pd.DataFrame(records)


def summarize() -> dict:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sealed = pd.read_parquet(ROOT / "data/logic_final/smpt_per_query.parquet")
    timing = pd.read_csv(REPORT / "timing_repeats.csv")
    if timing.groupby("method").repetition.nunique().to_dict() != dict.fromkeys(
        METHODS, 20
    ):
        raise ValueError("Twenty repetitions per operational method are required")
    if (
        len(timing) != 20 * len(METHODS) * 5
        or timing.duplicated(["method", "repetition", "budget_ms"]).any()
    ):
        raise ValueError("Repeated timing rows are missing or duplicated")
    if sealed.groupby(["method", "budget_ms"]).query_id.nunique().min() != 101:
        raise ValueError("Sealed per-query rows are incomplete")
    family = (
        sealed.groupby(["origin_family", "method", "budget_ms"], as_index=False)
        .agg(
            queries=("query_id", "nunique"), verified_recall=("verified_recall", "mean")
        )
        .sort_values(["origin_family", "method", "budget_ms"])
    )
    family.to_csv(REPORT / "final_family_results.csv", index=False, lineterminator="\n")
    paired = paired_intervals(sealed)
    paired.to_csv(
        REPORT / "final_paired_intervals.csv", index=False, lineterminator="\n"
    )
    summary = (
        timing.groupby(["method", "budget_ms"], as_index=False)
        .agg(
            repetitions=("repetition", "nunique"),
            warm_recall_median=("warm_verified_recall", "median"),
            warm_recall_p05=("warm_verified_recall", lambda x: x.quantile(0.05)),
            warm_recall_p95=("warm_verified_recall", lambda x: x.quantile(0.95)),
            warm_latency_p50_median_ms=("warm_p50_latency_ms", "median"),
            warm_latency_p95_median_ms=("warm_p95_latency_ms", "median"),
            cold_start_median_ms=("cold_start_ms", "median"),
            cold_start_p95_ms=("cold_start_ms", lambda x: x.quantile(0.95)),
            cold_first_recall_median=("cold_first_recall", "median"),
            cold_first_request_median_ms=("cold_first_request_ms", "median"),
            peak_rss_median_mb=("peak_rss_mb", "median"),
        )
        .sort_values(["method", "budget_ms"])
    )
    summary.to_csv(REPORT / "timing_summary.csv", index=False, lineterminator="\n")

    results = pd.read_csv(REPORT / "final_smpt_results.csv")
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    for method in METHODS:
        subset = results[results.method == method].sort_values("budget_ms")
        axis.plot(subset.budget_ms, subset.verified_recall, marker="o", label=method)
    axis.set(xlabel="Wall time budget (ms)", ylabel="Verified Recall", ylim=(0, 1.02))
    axis.set_title("Sealed SMPT test: one frozen evaluation")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "stage16_sealed_verified_recall.png", dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    at20 = timing[timing.budget_ms == 20]
    axis.boxplot(
        [at20.loc[at20.method == method, "warm_verified_recall"] for method in METHODS],
        tick_labels=METHODS,
        showmeans=True,
    )
    axis.set(ylabel="Warm Verified Recall @20 ms", ylim=(0, 1.02))
    axis.set_title("Development: 20 randomized method-order repetitions")
    axis.tick_params(axis="x", labelrotation=15)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "stage16_dev_timing_repeats.png", dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.boxplot(
        [at20.loc[at20.method == method, "cold_start_ms"] for method in METHODS],
        tick_labels=METHODS,
    )
    axis.set(ylabel="Cold startup to first answer (ms)")
    axis.set_title("Development: cold process + parse + index load + first query")
    axis.tick_params(axis="x", labelrotation=15)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "stage16_dev_cold_start.png", dpi=170)
    plt.close(fig)

    phases = pd.read_csv(REPORT / "symbolic_profile_phases.csv")
    labels = ["parse", "namespace", "unused signature", "ranking"]
    columns = ["parse_ms", "namespace_ms", "signature_ms", "rank_ms"]
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.bar(labels, [phases[name].median() for name in columns])
    axis.set(ylabel="Median dev query phase (ms)")
    axis.set_title("Strong symbolic: request preparation dominates ranking")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "stage16_symbolic_profile.png", dpi=170)
    plt.close(fig)
    return {
        "test_queries": sealed.query_id.nunique(),
        "dev_timing_repetitions": int(timing.repetition.nunique()),
        "dev_timing_queries_per_repetition": 20,
        "test_origin_families": int(sealed.origin_family.nunique()),
        "methods": METHODS,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
