"""One confirmatory evaluation of Stage 16 frozen methods on sealed SMPT.

No fitting, parameter selection, or repeat evaluation on the sealed test.
"""

from __future__ import annotations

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

from scripts.label_logic_final import load_smpt
from scripts.label_logic_multisource import namespace, validate_complete
from src.logic.real_data import ast_size, parse_expression
from src.logic.real_index import IncrementalVerifier, SymbolicIndex, compile_expression
from src.logic.strong_index import EnhancedSymbolicIndex, compile_linear_expression
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever


def budget_metrics(
    trace: list[tuple[int, float, int]],
    setup_ms: float,
    budget: int,
    relevant_count: int,
) -> tuple[float, float, int, int]:
    accepted = [item for item in trace if item[1] <= budget]
    last = accepted[-1] if accepted else (0, setup_ms, 0)
    if setup_ms > budget:
        return 0.0, setup_ms, 0, 0
    overrun = next((item for item in trace if item[1] > budget), None)
    actual_ms = overrun[1] if overrun else last[1]
    return (
        last[2] / relevant_count,
        actual_ms,
        last[0],
        overrun[0] if overrun else last[0],
    )


def retrieval_metrics(order: list[str], relevant: set[str]) -> dict:
    first = next(
        (rank for rank, name in enumerate(order[:10], 1) if name in relevant), None
    )
    return {
        "hit_at_1": float(bool(order) and order[0] in relevant),
        "recall_at_5": len(set(order[:5]) & relevant) / len(relevant),
        "recall_at_10": len(set(order[:10]) & relevant) / len(relevant),
        "recall_at_100": len(set(order[:100]) & relevant) / len(relevant),
        "mrr_at_10": 1 / first if first else 0.0,
    }


def evaluate() -> dict:
    config = yaml.safe_load(
        (ROOT / "configs/logic_final.yaml").read_text(encoding="utf-8")
    )
    report_dir = ROOT / "reports/logic"
    aggregate_path = report_dir / "final_smpt_results.csv"
    if aggregate_path.exists():
        raise FileExistsError(
            "Sealed SMPT has already been evaluated; no repeated test runs"
        )
    label_manifest = json.loads(
        (ROOT / "data/logic_final/smpt_label_manifest.json").read_text(encoding="utf-8")
    )
    qrels_path = ROOT / "data/logic_final/smpt_qrels.parquet"
    if (
        not label_manifest["complete"]
        or hashlib.sha256(qrels_path.read_bytes()).hexdigest()
        != label_manifest["qrels_sha256"]
    ):
        raise ValueError("Incomplete or changed sealed-test qrels")
    if not label_manifest["eligible_for_metrics"]:
        raise ValueError("Sealed SMPT test does not meet the preregistered gate")
    full = load_smpt(config)
    validation = pd.read_csv(report_dir / "final_smpt_validation.csv")
    frame = full[
        full.formula_id.isin(validation.loc[validation.eligible, "formula_id"])
    ]
    ids = sorted(frame.formula_id)
    qrels = pd.read_parquet(qrels_path)
    validate_complete(qrels, ids)
    if (qrels.status == "UNKNOWN").any():
        raise ValueError("This run requires fully decided qrels")
    positives = (
        qrels[qrels.status == "UNSAT"].groupby("query_id").doc_id.apply(set).to_dict()
    )
    queries = sorted(positives)
    if len(queries) < config["test_min_evaluable_positive_queries"]:
        raise ValueError("Too few fully decided positive queries")
    row_by_id = frame.set_index("formula_id")
    started = perf_counter()
    originals = {
        row.formula_id: parse_expression(row.original_formula)
        for row in frame.itertuples()
    }
    expressions = {
        row.formula_id: namespace(originals[row.formula_id], row.family_id)
        for row in frame.itertuples()
    }
    common_parse_s = perf_counter() - started
    texts = {name: originals[name].sexpr() for name in ids}
    started = perf_counter()
    bm25 = BM25Retriever(config["bm25_k1"], config["bm25_b"]).fit(
        [Document(name, texts[name]) for name in ids]
    )
    bm25_build_s = perf_counter() - started
    started = perf_counter()
    cost_document_sizes = {name: ast_size(originals[name]) for name in ids}
    cost_build_s = perf_counter() - started
    old = SymbolicIndex(expressions)
    strong = EnhancedSymbolicIndex(expressions, dnf_limit=config["strong_dnf_limit"])
    qrel_index = qrels.set_index(["query_id", "doc_id"])
    methods = [
        "BM25",
        "BM25 + cost proxy",
        "Symbolic v14",
        "Strong symbolic",
        "Random diagnostic",
        "Oracle diagnostic",
    ]
    budgets = config["time_budgets_ms"]
    process = psutil.Process()
    rows = []
    for number, query_id in enumerate(queries, 1):
        candidates = [name for name in ids if name != query_id]
        for method in (
            methods[(number - 1) % len(methods) :]
            + methods[: (number - 1) % len(methods)]
        ):
            if method == "Oracle diagnostic":
                observed = qrel_index.loc[query_id]
                order = sorted(
                    candidates,
                    key=lambda name: (
                        name not in positives[query_id],
                        float(
                            observed.loc[name, "conversion_ms"]
                            + observed.loc[name, "solve_ms"]
                        ),
                        name,
                    ),
                )
                started = perf_counter()  # privileged ordering is not charged
            else:
                started = perf_counter()
                if method in {"BM25", "BM25 + cost proxy"}:
                    hits = bm25.search(texts[query_id], len(ids))
                    order = [hit.doc_id for hit in hits if hit.doc_id != query_id]
                    if method == "BM25 + cost proxy":
                        score = {hit.doc_id: hit.score for hit in hits}
                        query_size = ast_size(
                            parse_expression(
                                row_by_id.loc[query_id, "original_formula"]
                            )
                        )
                        order.sort(
                            key=lambda name: (
                                -(score[name] + config["cost_proxy_score_floor"])
                                / (
                                    config["cost_proxy_epsilon"]
                                    + (query_size + cost_document_sizes[name])
                                    / config["cost_proxy_ast_divisor"]
                                )
                                ** config["cost_proxy_exponent"],
                                name,
                            )
                        )
                elif method == "Random diagnostic":
                    order = candidates.copy()
                    random.Random(config["seed"] ^ int(query_id[:8], 16)).shuffle(order)
                else:
                    fresh = namespace(
                        parse_expression(row_by_id.loc[query_id, "original_formula"]),
                        row_by_id.loc[query_id, "family_id"],
                    )
                    if method == "Symbolic v14":
                        compile_expression(fresh)
                        order = old.rank(query_id, candidates)
                    else:
                        compile_linear_expression(fresh)
                        order = strong.rank(query_id, candidates)
            setup_ms = (perf_counter() - started) * 1000
            verifier = IncrementalVerifier(
                expressions[query_id], config["pair_timeout_ms"]
            )
            trace = []
            confirmed = 0
            for position, doc_id in enumerate(order, 1):
                if (perf_counter() - started) * 1000 >= max(budgets):
                    break
                outcome = verifier.check(expressions[doc_id])[0].upper()
                if outcome != qrel_index.loc[(query_id, doc_id), "status"]:
                    raise AssertionError("Live sealed-test solver outcome changed")
                if outcome == "UNSAT":
                    confirmed += 1
                trace.append((position, (perf_counter() - started) * 1000, confirmed))
            rank_metrics = retrieval_metrics(order, positives[query_id])
            for budget in budgets:
                recall, latency, accepted, attempted = budget_metrics(
                    trace, setup_ms, budget, len(positives[query_id])
                )
                rows.append(
                    {
                        "method": method,
                        "query_id": query_id,
                        "origin_family": row_by_id.loc[query_id, "origin_family"],
                        "budget_ms": budget,
                        "verified_recall": recall,
                        "latency_ms": latency,
                        "setup_ms": setup_ms,
                        "accepted_calls": accepted,
                        "attempted_calls": attempted,
                        "rss_mb": process.memory_info().rss / 2**20,
                        **rank_metrics,
                    }
                )
        if number % 20 == 0:
            print(f"evaluated {number}/{len(queries)} sealed queries", flush=True)
    per_query = pd.DataFrame(rows)
    (ROOT / "data/logic_final").mkdir(parents=True, exist_ok=True)
    per_query.to_parquet(ROOT / "data/logic_final/smpt_per_query.parquet", index=False)
    aggregate = per_query.groupby(["method", "budget_ms"], as_index=False).agg(
        verified_recall=("verified_recall", "mean"),
        p50_latency_ms=("latency_ms", "median"),
        p95_latency_ms=("latency_ms", lambda series: float(series.quantile(0.95))),
        p95_setup_ms=("setup_ms", lambda series: float(series.quantile(0.95))),
        mean_accepted_calls=("accepted_calls", "mean"),
        hit_at_1=("hit_at_1", "mean"),
        recall_at_5=("recall_at_5", "mean"),
        recall_at_10=("recall_at_10", "mean"),
        recall_at_100=("recall_at_100", "mean"),
        mrr_at_10=("mrr_at_10", "mean"),
        peak_rss_mb=("rss_mb", "max"),
        queries=("query_id", "nunique"),
    )
    builds = {
        "BM25": bm25_build_s,
        "BM25 + cost proxy": bm25_build_s + cost_build_s,
        "Symbolic v14": old.build_seconds,
        "Strong symbolic": strong.build_seconds,
        "Random diagnostic": 0.0,
        "Oracle diagnostic": 0.0,
    }
    aggregate["index_build_s"] = aggregate.method.map(builds)
    aggregate["common_parse_s"] = common_parse_s
    aggregate["status"] = aggregate.method.map(
        lambda method: (
            "privileged_upper_bound"
            if method == "Oracle diagnostic"
            else "measured_test"
        )
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path.write_bytes(
        aggregate.to_csv(index=False, lineterminator="\n").encode()
    )
    proofs = {}
    for name, index in (("Symbolic v14", old), ("Strong symbolic", strong)):
        hits = [(q, d) for q in queries for d in ids if d != q and index.proved(q, d)]
        proofs[name] = {
            "sound_proofs": len(hits),
            "false_proofs": sum(
                qrel_index.loc[(q, d), "status"] != "UNSAT" for q, d in hits
            ),
        }
    summary = {
        "protocol_commit": "dfbd7b4",
        "test": "stage14_sealed_smpt",
        "formulas": len(ids),
        "evaluated_queries": len(queries),
        "complete_pairs": len(qrels),
        "positive_pairs": int((qrels.status == "UNSAT").sum()),
        "proofs": proofs,
        "common_parse_s": common_parse_s,
        "index_build_s": builds,
        "qrels_sha256": label_manifest["qrels_sha256"],
        "results_sha256": hashlib.sha256(aggregate_path.read_bytes()).hexdigest(),
        "per_query_sha256": hashlib.sha256(
            (ROOT / "data/logic_final/smpt_per_query.parquet").read_bytes()
        ).hexdigest(),
        "method_order": "rotating_round_robin_by_sorted_query_id",
        "frozen_config_sha256": hashlib.sha256(
            (ROOT / "configs/logic_final.yaml").read_bytes()
        ).hexdigest(),
    }
    (report_dir / "final_smpt_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
