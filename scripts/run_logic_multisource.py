"""Measure complete dev-pool retrieval and live SMT verification at fixed budgets.

Learning is gated off while native positives come from only one generator. The
oracle uses complete labels and measured costs solely as a diagnostic bound.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import psutil
import yaml

from scripts.label_logic_multisource import namespace, validate_complete
from src.logic.real_data import ast_size, parse_expression
from src.logic.real_index import IncrementalVerifier, SymbolicIndex, compile_expression
from src.logic.strong_index import EnhancedSymbolicIndex, compile_linear_expression
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever


def paired_cluster_ci(
    values: pd.DataFrame, left: str, right: str, budget: int, seed: int, repeats: int
) -> tuple[float, float, float]:
    subset = values[values.budget_ms == budget]
    pivot = subset.pivot(index="query_id", columns="method", values="verified_recall")
    families = subset.drop_duplicates("query_id").set_index("query_id").origin_family
    differences = pivot[left] - pivot[right]
    grouped = {
        family: differences[families == family].to_numpy()
        for family in families.unique()
    }
    family_names = sorted(grouped)
    randomizer = random.Random(seed)
    bootstrap = []
    for _ in range(repeats):
        sample = [randomizer.choice(family_names) for _ in family_names]
        points = [float(value) for family in sample for value in grouped[family]]
        bootstrap.append(sum(points) / len(points))
    series = pd.Series(bootstrap)
    return (
        float(differences.mean()),
        float(series.quantile(0.025)),
        float(series.quantile(0.975)),
    )


def evaluate(config_path: Path, *, max_queries: int | None = None) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    old_seal = ROOT / "data/logic_real/test_seal.json"
    if (
        hashlib.sha256(old_seal.read_bytes()).hexdigest()
        != config["stage14_test_seal_sha256"]
    ):
        raise ValueError("Stage 14 sealed test checksum changed")
    frame = pd.read_parquet(
        ROOT / "data/logic_real/formulas.parquet", filters=[("split", "==", "dev")]
    ).sort_values("formula_id")
    ids = frame.formula_id.tolist()
    data = ROOT / "data/logic_multisource"
    source_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    new_seal_hash = hashlib.sha256(
        (data / "unseen_source_test_seal.json").read_bytes()
    ).hexdigest()
    if source_manifest["new_test_seal_sha256"] != new_seal_hash:
        raise ValueError("Stage 15 sealed source checksum changed")
    qrels = pd.read_parquet(data / "native_qrels.parquet")
    label_manifest = json.loads(
        (data / "native_qrels_manifest.json").read_text(encoding="utf-8")
    )
    if label_manifest.get("qrels_sha256"):
        observed_sha256 = hashlib.sha256(
            (data / "native_qrels.parquet").read_bytes()
        ).hexdigest()
        if label_manifest["qrels_sha256"] != observed_sha256:
            raise ValueError("Development qrels checksum mismatch")
    validate_complete(qrels, ids)
    if (qrels.status == "UNKNOWN").any():
        raise ValueError("Evaluation pool has unverified pairs")
    positive = (
        qrels[qrels.status == "UNSAT"].groupby("query_id").doc_id.apply(set).to_dict()
    )
    queries = sorted(positive)
    if max_queries is not None:
        queries = queries[:max_queries]
    if len(queries) < 100 and max_queries is None:
        raise ValueError("Fewer than 100 positive dev queries")
    row_by_id = frame.set_index("formula_id")
    build_start = perf_counter()
    originals = {
        row.formula_id: parse_expression(row.original_formula)
        for row in frame.itertuples()
    }
    expressions = {
        row.formula_id: namespace(originals[row.formula_id], row.family_id)
        for row in frame.itertuples()
    }
    common_parse_s = perf_counter() - build_start
    texts = {name: originals[name].sexpr() for name in ids}
    start = perf_counter()
    bm25 = BM25Retriever().fit([Document(name, texts[name]) for name in ids])
    bm25_build_s = perf_counter() - start
    start = perf_counter()
    cost_document_sizes = {name: ast_size(originals[name]) for name in ids}
    cost_feature_build_s = perf_counter() - start
    old = SymbolicIndex(expressions)
    configurations = {
        "Strong symbolic": {},
        "Ablation: no DNF": {"use_dnf": False},
        "Ablation: no bounds": {"use_bounds": False},
        "Ablation: no trie": {"use_trie": False},
    }
    indices = {
        name: EnhancedSymbolicIndex(expressions, dnf_limit=16, **options)
        for name, options in configurations.items()
    }
    outcomes = qrels.set_index(["query_id", "doc_id"])
    methods = [
        "BM25",
        "BM25 + cost proxy",
        "Symbolic v14",
        *indices,
        "Oracle diagnostic",
    ]
    budgets = config["time_budgets_ms"]
    process = psutil.Process()
    records = []

    def run_one(method: str, number: int, query_id: str) -> None:
        candidates = [name for name in ids if name != query_id]
        # The oracle's privileged ordering work is deliberately excluded.
        if method == "Oracle diagnostic":
            observed = outcomes.loc[query_id]
            order = sorted(
                candidates,
                key=lambda name: (
                    name not in positive[query_id],
                    float(
                        observed.loc[name, "conversion_ms"]
                        + observed.loc[name, "solve_ms"]
                    ),
                    name,
                ),
            )
            started = perf_counter()
        else:
            started = perf_counter()
            if method in {"BM25", "BM25 + cost proxy"}:
                hits = bm25.search(texts[query_id], len(ids))
                order = [hit.doc_id for hit in hits if hit.doc_id != query_id]
                if method == "BM25 + cost proxy":
                    score = {hit.doc_id: hit.score for hit in hits}
                    query_size = ast_size(
                        parse_expression(row_by_id.loc[query_id, "original_formula"])
                    )
                    order.sort(
                        key=lambda name: (
                            -(score[name] + 1e-6)
                            / (1 + (query_size + cost_document_sizes[name]) / 100)
                            ** 0.5,
                            name,
                        )
                    )
            else:
                query_expr = namespace(
                    parse_expression(row_by_id.loc[query_id, "original_formula"]),
                    row_by_id.loc[query_id, "family_id"],
                )
                if method == "Symbolic v14":
                    compile_expression(query_expr)
                    order = old.rank(query_id, candidates)
                else:
                    compile_linear_expression(query_expr)
                    order = indices[method].rank(query_id, candidates)
        verifier = IncrementalVerifier(expressions[query_id], config["pair_timeout_ms"])
        setup_ms = (perf_counter() - started) * 1000
        trace = []
        verified = 0
        for position, doc_id in enumerate(order, 1):
            if (perf_counter() - started) * 1000 >= max(budgets):
                break
            status = verifier.check(expressions[doc_id])[0].upper()
            if status != outcomes.loc[(query_id, doc_id), "status"]:
                raise AssertionError(
                    "Live solver outcome disagrees with complete qrels"
                )
            elapsed = (perf_counter() - started) * 1000
            if status == "UNSAT":
                verified += 1
            trace.append((position, elapsed, verified))
        for budget in budgets:
            accepted = [item for item in trace if item[1] <= budget]
            last = accepted[-1] if accepted else (0, setup_ms, 0)
            overrun = next((item for item in trace if item[1] > budget), None)
            actual = overrun[1] if overrun else last[1]
            if setup_ms > budget:
                actual = setup_ms
            records.append(
                {
                    "method": method,
                    "query_id": query_id,
                    "origin_family": row_by_id.loc[query_id, "origin_family"],
                    "budget_ms": budget,
                    "verified_recall": last[2] / len(positive[query_id])
                    if setup_ms <= budget
                    else 0.0,
                    "confirmed": last[2] if setup_ms <= budget else 0,
                    "accepted_calls": last[0] if setup_ms <= budget else 0,
                    "attempted_calls": (
                        0 if setup_ms > budget else overrun[0] if overrun else last[0]
                    ),
                    "latency_ms": actual,
                    "setup_ms": setup_ms,
                    "rss_mb": process.memory_info().rss / 2**20,
                    "operational": method != "Oracle diagnostic",
                }
            )
        if number % 35 == 0:
            print(f"{method}: {number}/{len(queries)}", flush=True)

    for number, query_id in enumerate(queries, 1):
        offset = (number - 1) % len(methods)
        rotated = methods[offset:] + methods[:offset]
        for method in rotated:
            run_one(method, number, query_id)
    per_query = pd.DataFrame(records)
    data.mkdir(parents=True, exist_ok=True)
    per_query.to_parquet(data / "ranking_per_query.parquet", index=False)
    build_s = {
        "BM25": bm25_build_s,
        "BM25 + cost proxy": bm25_build_s + cost_feature_build_s,
        "Symbolic v14": old.build_seconds,
        "Oracle diagnostic": 0.0,
        **{name: index.build_seconds for name, index in indices.items()},
    }
    aggregate = per_query.groupby(["method", "budget_ms"], as_index=False).agg(
        verified_recall=("verified_recall", "mean"),
        p50_latency_ms=("latency_ms", "median"),
        p95_latency_ms=("latency_ms", lambda s: float(s.quantile(0.95))),
        p95_setup_ms=("setup_ms", lambda s: float(s.quantile(0.95))),
        mean_accepted_calls=("accepted_calls", "mean"),
        mean_attempted_calls=("attempted_calls", "mean"),
        peak_rss_mb=("rss_mb", "max"),
        queries=("query_id", "nunique"),
    )
    aggregate["index_build_s"] = aggregate.method.map(build_s)
    aggregate["common_parse_s"] = common_parse_s
    aggregate["status"] = aggregate.method.map(
        lambda value: (
            "privileged_upper_bound" if value == "Oracle diagnostic" else "measured_dev"
        )
    )
    for method in ("CatBoostRanker", "Budget-Aware Ranker"):
        for budget in budgets:
            aggregate.loc[len(aggregate)] = {
                "method": method,
                "budget_ms": budget,
                "status": "not_trained_diversity_gate",
            }
    reports = ROOT / "reports/logic"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "ranking_results.csv").write_bytes(
        aggregate.to_csv(index=False, lineterminator="\n").encode()
    )
    ablations = aggregate[
        aggregate.method.str.startswith("Ablation:")
        | (aggregate.method == "Strong symbolic")
    ]
    (reports / "ablation_results.csv").write_bytes(
        ablations.to_csv(index=False, lineterminator="\n").encode()
    )
    intervals = []
    for budget in budgets:
        for left, right in (
            ("Strong symbolic", "BM25"),
            ("Strong symbolic", "Symbolic v14"),
            ("Oracle diagnostic", "Strong symbolic"),
        ):
            delta, lower, upper = paired_cluster_ci(
                per_query,
                left,
                right,
                budget,
                config["bootstrap_seed"],
                config["bootstrap_replicates"],
            )
            intervals.append(
                {
                    "left": left,
                    "right": right,
                    "budget_ms": budget,
                    "delta_recall": delta,
                    "ci95_low": lower,
                    "ci95_high": upper,
                    "cluster": "SMPT origin family",
                    "clusters": int(per_query.origin_family.nunique()),
                }
            )
    (reports / "paired_intervals.csv").write_bytes(
        pd.DataFrame(intervals).to_csv(index=False, lineterminator="\n").encode()
    )
    proof_report = {}
    for name, index in {"Symbolic v14": old, **indices}.items():
        proofs = [(q, d) for q in queries for d in ids if q != d and index.proved(q, d)]
        proof_report[name] = {
            "proved": len(proofs),
            "false_proofs": sum(
                outcomes.loc[(q, d), "status"] != "UNSAT" for q, d in proofs
            ),
            "trie_nodes": getattr(getattr(index, "trie", None), "nodes", 0),
            "build_s": build_s[name],
        }
    summary = {
        "dev_source_generators_with_native_positive_pairs": ["20220307-SMPT"],
        "native_documents": len(ids),
        "native_queries_with_positive": len(positive),
        "evaluated_queries": len(queries),
        "complete_pair_labels": len(qrels),
        "positive_pairs": int((qrels.status == "UNSAT").sum()),
        "unknown_pairs": int((qrels.status == "UNKNOWN").sum()),
        "proofs": proof_report,
        "common_parse_s": common_parse_s,
        "cost_feature_build_s": cost_feature_build_s,
        "random_seed": config["seed"],
        "method_order": "rotating_round_robin_by_sorted_query_id",
        "learning_gate": "closed: no independent second generator with native positive relations",
    }
    (data / "ranking_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/logic_multisource.yaml"
    )
    parser.add_argument("--max-queries", type=int)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config, max_queries=args.max_queries), indent=2))
