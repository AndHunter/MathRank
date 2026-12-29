"""Fully verify a dev pool and compare fixed rankings under measured budgets."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import psutil
import yaml
from scipy.stats import spearmanr

from src.logic.real_data import parse_expression
from src.logic.real_index import IncrementalVerifier, SymbolicIndex, ast_similarity
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json_lf(path: Path, payload: dict) -> None:
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def write_csv_lf(frame: pd.DataFrame, path: Path) -> None:
    path.write_bytes(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def round_robin(rows: pd.DataFrame, count: int, seed: int) -> list[str]:
    randomizer = random.Random(seed)
    groups = defaultdict(list)
    for row in rows.itertuples():
        groups[row.origin_family].append(row.formula_id)
    for values in groups.values():
        randomizer.shuffle(values)
    result = []
    while len(result) < count and any(groups.values()):
        for family in sorted(groups):
            if groups[family] and len(result) < count:
                result.append(groups[family].pop())
    return result


def prepare_pool(formulas: pd.DataFrame, config: dict) -> tuple[list[str], list[str]]:
    dev = formulas[formulas.split == "dev"]
    if len(dev) < config["dev_document_count"]:
        raise ValueError(
            f"Only {len(dev)} dev formulas; need {config['dev_document_count']}"
        )
    docs = round_robin(dev, config["dev_document_count"], config["seed"])
    queries = round_robin(
        dev[dev.formula_id.isin(docs)], config["dev_query_count"], config["seed"] + 1
    )
    return docs, queries


def validate_type_mapping(
    signatures: dict[str, dict[str, str]], queries: list[str], docs: list[str]
) -> None:
    for query in queries:
        left = signatures[query]
        for document in docs:
            right = signatures[document]
            if any(left[name] != right[name] for name in left.keys() & right.keys()):
                raise ValueError("Shared variable name has conflicting sorts")


def build_qrels(
    queries: list[str], docs: list[str], expressions: dict, timeout_ms: int
) -> pd.DataFrame:
    rows = []
    for index, query_id in enumerate(queries, 1):
        verifier = IncrementalVerifier(expressions[query_id], timeout_ms)
        for doc_id in docs:
            if doc_id == query_id:
                continue
            status, conversion_ms, solve_ms, model_ms, counterexample = verifier.check(
                expressions[doc_id]
            )
            rows.append(
                {
                    "query_id": query_id,
                    "doc_id": doc_id,
                    "status": status.upper(),
                    "relation": {
                        "unsat": "IMPLIES",
                        "sat": "DOES_NOT_IMPLY",
                        "unknown": "UNKNOWN",
                    }[status],
                    "conversion_ms": conversion_ms,
                    "solve_ms": solve_ms,
                    "model_ms": model_ms,
                    "has_counterexample": counterexample,
                }
            )
        if index % 10 == 0:
            print(f"labelled {index}/{len(queries)} queries", flush=True)
    return pd.DataFrame(rows)


def validate_qrels(qrels: pd.DataFrame, queries: list[str], docs: list[str]) -> None:
    expected = {(query, doc) for query in queries for doc in docs if query != doc}
    observed = list(zip(qrels.query_id, qrels.doc_id, strict=True))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Qrels must contain every non-self pair exactly once")
    if not set(qrels.status).issubset({"SAT", "UNSAT", "UNKNOWN"}):
        raise ValueError("Invalid solver outcome in qrels")
    if any((qrels.status == "SAT") != qrels.has_counterexample):
        raise ValueError("Counterexample flag disagrees with solver outcome")


def order_bm25(model: BM25Retriever, text: str, excluded: str, size: int) -> list[str]:
    return [hit.doc_id for hit in model.search(text, size) if hit.doc_id != excluded]


def budget_prefix(
    trace: list[tuple[int, float, int]], setup_ms: float, budget_ms: float
) -> tuple[int, int, int, float]:
    """Count only results before deadline, but charge the first overrun call."""
    eligible = [row for row in trace if row[1] <= budget_ms]
    last = eligible[-1] if eligible else (0, setup_ms, 0)
    if setup_ms > budget_ms:
        return last[2], last[0], 0, setup_ms
    overrun = next((row for row in trace if row[1] > budget_ms), None)
    return (
        last[2],
        last[0],
        overrun[0] if overrun else last[0],
        overrun[1] if overrun else last[1],
    )


def e5_orders(
    docs: list[str], queries: list[str], texts: dict[str, str]
) -> tuple[dict[str, list[str]], float, dict[str, float], str]:
    from src.models.encoder import EncoderSpec
    from src.retrieval.dense import DenseRetriever

    spec = EncoderSpec(
        model_id="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        family="e5",
        max_length=512,
        batch_size=16,
        device="auto",
    )
    model = DenseRetriever(
        spec,
        ROOT / "data/model_cache/hub",
        ROOT / "data/logic_real/cache",
        backend="numpy",
    )
    model.fit([Document(name, texts[name]) for name in docs])
    orders = {}
    times = {}
    for query_id in queries:
        hits, encode_ms, search_ms, _ = model.search_with_timing(
            texts[query_id], len(docs)
        )
        orders[query_id] = [hit.doc_id for hit in hits if hit.doc_id != query_id]
        times[query_id] = encode_ms + search_ms
    build = (
        model.model_load_seconds
        + model.document_encode_seconds
        + model.index_build_seconds
    )
    return orders, build, times, model._encoder().device


def benchmark(
    config_path: Path, *, skip_e5: bool = False, rebuild_qrels: bool = False
) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_dir = ROOT / "data/logic_real"
    report_dir = ROOT / "reports/logic"
    report_dir.mkdir(parents=True, exist_ok=True)
    formulas_path = data_dir / "formulas.parquet"
    frame = pd.read_parquet(formulas_path)
    docs, queries = prepare_pool(frame, config)
    rows = frame.set_index("formula_id").to_dict("index")
    typed = {
        name: dict(ast.literal_eval(rows[name]["variable_signature"])) for name in docs
    }
    validate_type_mapping(typed, queries, docs)
    t0 = perf_counter()
    expressions = {
        name: parse_expression(rows[name]["original_formula"]) for name in docs
    }
    parse_seconds = perf_counter() - t0
    query_parse_ms = {}
    for query_id in queries:
        started = perf_counter()
        parse_expression(rows[query_id]["original_formula"])
        query_parse_ms[query_id] = (perf_counter() - started) * 1000
    texts = {name: expressions[name].sexpr() for name in docs}
    qrels_path = data_dir / "dev_qrels.parquet"
    pool_digest = hashlib.sha256(
        json.dumps([docs, queries], sort_keys=True).encode()
    ).hexdigest()
    label_manifest = data_dir / "qrels_manifest.json"
    if not rebuild_qrels and qrels_path.exists() and label_manifest.exists():
        old = json.loads(label_manifest.read_text(encoding="utf-8"))
        if old.get("pool_sha256") != pool_digest:
            raise ValueError("Existing qrels belong to a different dev pool")
        if old.get("qrels_sha256") != sha256_file(qrels_path):
            raise ValueError("Existing qrels checksum mismatch")
        qrels = pd.read_parquet(qrels_path)
    else:
        qrels = build_qrels(queries, docs, expressions, config["pair_timeout_ms"])
        qrels.to_parquet(qrels_path, index=False)
        write_json_lf(
            label_manifest,
            {"pool_sha256": pool_digest, "qrels_sha256": sha256_file(qrels_path)},
        )
    validate_qrels(qrels, queries, docs)
    write_csv_lf(qrels, report_dir / "dev_pair_results.csv")
    pool = frame[frame.formula_id.isin(docs)][
        [
            "formula_id",
            "source_path",
            "origin_family",
            "logic",
            "num_variables",
            "num_constraints",
            "ast_size",
        ]
    ].copy()
    pool["query"] = pool.formula_id.isin(queries)
    write_csv_lf(pool, report_dir / "dev_pool.csv")
    outcomes = dict(zip(zip(qrels.query_id, qrels.doc_id), qrels.status, strict=True))
    unknown_counts = qrels.groupby("query_id").status.apply(
        lambda s: (s == "UNKNOWN").sum()
    )
    valid_queries = [qid for qid in queries if unknown_counts[qid] == 0]
    positives = {
        qid: set(qrels[(qrels.query_id == qid) & (qrels.status == "UNSAT")].doc_id)
        for qid in valid_queries
    }
    valid_queries = [qid for qid in valid_queries if positives[qid]]
    print(
        "pair statuses",
        qrels.status.value_counts().to_dict(),
        "valid queries",
        len(valid_queries),
        flush=True,
    )
    start = perf_counter()
    bm25 = BM25Retriever().fit([Document(name, texts[name]) for name in docs])
    bm25_build = perf_counter() - start
    start = perf_counter()
    symbolic = SymbolicIndex(expressions)
    symbolic_build = perf_counter() - start
    methods = [
        "Random",
        "BM25",
        "AST Similarity",
        "Symbolic Index",
        "Full SMT",
        "Oracle Ranking",
        "BM25/cost heuristic",
    ]
    orders: dict[str, dict[str, list[str]]] = {name: {} for name in methods}
    rank_ms: dict[str, dict[str, float]] = {name: {} for name in methods}
    for qid in valid_queries:
        candidates = [name for name in docs if name != qid]
        randomizer = random.Random(config["seed"] ^ int(qid[:8], 16))
        random_order = candidates.copy()
        randomizer.shuffle(random_order)
        orders["Random"][qid] = random_order
        orders["Full SMT"][qid] = sorted(candidates)
        rank_ms["Random"][qid] = rank_ms["Full SMT"][qid] = 0.0
        start = perf_counter()
        bm25_hits = bm25.search(texts[qid], len(docs))
        orders["BM25"][qid] = [hit.doc_id for hit in bm25_hits if hit.doc_id != qid]
        rank_ms["BM25"][qid] = (perf_counter() - start) * 1000
        start = perf_counter()
        orders["AST Similarity"][qid] = sorted(
            candidates,
            key=lambda name: (
                -ast_similarity(symbolic.signatures[qid], symbolic.signatures[name]),
                name,
            ),
        )
        rank_ms["AST Similarity"][qid] = (perf_counter() - start) * 1000
        start = perf_counter()
        orders["Symbolic Index"][qid] = symbolic.rank(qid, candidates)
        rank_ms["Symbolic Index"][qid] = (perf_counter() - start) * 1000
        observed = qrels[qrels.query_id == qid].set_index("doc_id")
        orders["Oracle Ranking"][qid] = sorted(
            candidates,
            key=lambda name: (
                name not in positives[qid],
                float(
                    observed.loc[name, "conversion_ms"] + observed.loc[name, "solve_ms"]
                ),
                name,
            ),
        )
        rank_ms["Oracle Ranking"][qid] = 0.0  # Inaccessible privileged information.
        start = perf_counter()
        scores = {hit.doc_id: hit.score for hit in bm25_hits}
        eps = config["cost_heuristic_epsilon_ms"]
        alpha = config["cost_heuristic_alpha"]
        q_ast = symbolic.signatures[qid].ast_counts
        q_size = sum(q_ast.values())
        orders["BM25/cost heuristic"][qid] = sorted(
            candidates,
            key=lambda name: (
                -(scores[name] + 1e-6)
                / (
                    eps
                    + (q_size + sum(symbolic.signatures[name].ast_counts.values()))
                    / 100
                )
                ** alpha,
                name,
            ),
        )
        rank_ms["BM25/cost heuristic"][qid] = (perf_counter() - start) * 1000 + rank_ms[
            "BM25"
        ][qid]
    builds = {
        "Random": 0.0,
        "BM25": bm25_build,
        "AST Similarity": symbolic_build,
        "Symbolic Index": symbolic_build,
        "Full SMT": 0.0,
        "Oracle Ranking": 0.0,
        "BM25/cost heuristic": bm25_build + symbolic_build,
    }
    device = "not_run"
    records = []
    traces = []
    process = psutil.Process()
    methods_to_run = [
        *orders,
        *(["Frozen E5"] if not skip_e5 and valid_queries else []),
    ]
    for method in methods_to_run:
        if method == "Frozen E5":
            try:
                e5, builds[method], rank_ms[method], device = e5_orders(
                    docs, valid_queries, texts
                )
                orders[method] = e5
            except (ImportError, FileNotFoundError, RuntimeError) as error:
                print(
                    "E5 unavailable:",
                    type(error).__name__,
                    str(error)[:200],
                    flush=True,
                )
                continue
        by_query = orders[method]
        for qid in valid_queries:
            verifier = IncrementalVerifier(expressions[qid], config["pair_timeout_ms"])
            confirmed = 0
            query_preprocess_ms = query_parse_ms[qid]
            cumulative_ms = query_preprocess_ms + rank_ms[method][qid]
            query_trace = []
            for position, doc_id in enumerate(by_query[qid], 1):
                start = perf_counter()
                status, conversion_ms, solve_ms, model_ms, _ = verifier.check(
                    expressions[doc_id]
                )
                elapsed_ms = (perf_counter() - start) * 1000
                if status.upper() != outcomes[qid, doc_id]:
                    raise AssertionError(
                        "Pair status changed between full label and replay"
                    )
                confirmed += status == "unsat"
                cumulative_ms += elapsed_ms
                query_trace.append((position, cumulative_ms, confirmed))
                traces.append(
                    {
                        "method": method,
                        "query_id": qid,
                        "doc_id": doc_id,
                        "position": position,
                        "cumulative_ms": cumulative_ms,
                        "conversion_ms": conversion_ms,
                        "solve_ms": solve_ms,
                        "model_ms": model_ms,
                        "verified_positive": status == "unsat",
                    }
                )
            denominator = len(positives[qid])
            for budget in config["call_budgets"]:
                eligible = [row for row in query_trace if row[0] <= budget]
                last = (
                    eligible[-1]
                    if eligible
                    else (
                        0,
                        query_preprocess_ms + rank_ms[method][qid],
                        0,
                    )
                )
                records.append(
                    {
                        "method": method,
                        "query_id": qid,
                        "budget_type": "SMT calls",
                        "budget": budget,
                        "verified_recall": last[2] / denominator,
                        "latency_ms": last[1],
                        "query_preprocess_ms": query_preprocess_ms,
                        "cold_latency_ms": last[1]
                        + 1000 * (builds[method] + parse_seconds),
                        "calls": last[0],
                        "attempted_calls": last[0],
                        "deadline_overrun_ms": 0.0,
                        "index_build_s": builds[method],
                        "parse_build_s": parse_seconds,
                        "rss_mb": process.memory_info().rss / 2**20,
                    }
                )
            for budget in config["time_budgets_ms"]:
                initial_ms = query_preprocess_ms + rank_ms[method][qid]
                verified, accepted_calls, attempted_calls, actual_latency_ms = (
                    budget_prefix(query_trace, initial_ms, budget)
                )
                records.append(
                    {
                        "method": method,
                        "query_id": qid,
                        "budget_type": "elapsed ms",
                        "budget": budget,
                        "verified_recall": verified / denominator,
                        "latency_ms": actual_latency_ms,
                        "query_preprocess_ms": query_preprocess_ms,
                        "cold_latency_ms": actual_latency_ms
                        + 1000 * (builds[method] + parse_seconds),
                        "calls": accepted_calls,
                        "attempted_calls": attempted_calls,
                        "deadline_overrun_ms": max(actual_latency_ms - budget, 0),
                        "index_build_s": builds[method],
                        "parse_build_s": parse_seconds,
                        "rss_mb": process.memory_info().rss / 2**20,
                    }
                )
        print("replayed", method, flush=True)
    per_query = pd.DataFrame(records)
    write_csv_lf(per_query, report_dir / "scaling_per_query.csv")
    pd.DataFrame(traces).to_parquet(
        data_dir / "verification_traces.parquet", index=False
    )
    aggregate = per_query.groupby(
        ["method", "budget_type", "budget"], as_index=False
    ).agg(
        verified_recall=("verified_recall", "mean"),
        p50_latency_ms=("latency_ms", "median"),
        p95_latency_ms=("latency_ms", lambda s: float(s.quantile(0.95))),
        p95_cold_latency_ms=("cold_latency_ms", lambda s: float(s.quantile(0.95))),
        mean_calls=("calls", "mean"),
        mean_attempted_calls=("attempted_calls", "mean"),
        p95_deadline_overrun_ms=(
            "deadline_overrun_ms",
            lambda s: float(s.quantile(0.95)),
        ),
        index_build_s=("index_build_s", "first"),
        parse_build_s=("parse_build_s", "first"),
        peak_rss_mb=("rss_mb", "max"),
        queries=("query_id", "nunique"),
    )
    write_csv_lf(aggregate, report_dir / "scaling_results.csv")
    report = {
        "pool_sha256": pool_digest,
        "formulas_sha256": sha256_file(formulas_path),
        "qrels_sha256": sha256_file(qrels_path),
        "dev_documents": len(docs),
        "dev_queries": len(queries),
        "complete_pairs": len(qrels),
        "status_counts": qrels.status.value_counts().to_dict(),
        "fully_decided_queries_with_positive": len(valid_queries),
        "excluded_unknown_queries": int((unknown_counts > 0).sum()),
        "excluded_zero_positive_queries": len(queries)
        - int((unknown_counts > 0).sum())
        - len(valid_queries),
        "e5_device": device,
        "query_parse_ms_p95": float(pd.Series(query_parse_ms).quantile(0.95)),
        "symbolic_proofs": sum(
            symbolic.proved(qid, did)
            for qid in valid_queries
            for did in docs
            if did != qid
        ),
        "symbolic_proof_errors": sum(
            symbolic.proved(qid, did) and outcomes[qid, did] != "UNSAT"
            for qid in valid_queries
            for did in docs
            if did != qid
        ),
        "solve_ms_quantiles": qrels.solve_ms.quantile([0.5, 0.9, 0.95, 0.99]).to_dict(),
        "model_replay_ms_quantiles": qrels.loc[qrels.status == "SAT", "model_ms"]
        .quantile([0.5, 0.95, 0.99])
        .to_dict(),
        "cost_vs_ast_spearman": float(
            spearmanr(
                qrels.solve_ms,
                [
                    rows[q]["ast_size"] + rows[d]["ast_size"]
                    for q, d in zip(qrels.query_id, qrels.doc_id, strict=True)
                ],
            ).statistic
        ),
        "methods": sorted(orders),
        "random_seed": config["seed"],
        "e5_revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "e5_weights_sha256": (
            sha256_file(
                ROOT
                / "data/model_cache/hub/models--intfloat--multilingual-e5-small/snapshots"
                / "614241f622f53c4eeff9890bdc4f31cfecc418b3/model.safetensors"
            )
            if "Frozen E5" in orders
            else None
        ),
        "python_version": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "z3-solver",
                "zstandard",
                "torch",
                "transformers",
                "numpy",
                "scipy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "psutil",
            )
        },
        "scaling_sha256": sha256_file(report_dir / "scaling_results.csv"),
        "per_query_sha256": sha256_file(report_dir / "scaling_per_query.csv"),
        "dev_pair_results_sha256": sha256_file(report_dir / "dev_pair_results.csv"),
    }
    write_json_lf(report_dir / "real_results_manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/logic_real.yaml")
    parser.add_argument("--skip-e5", action="store_true")
    parser.add_argument("--rebuild-qrels", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            benchmark(
                args.config, skip_e5=args.skip_e5, rebuild_qrels=args.rebuild_qrels
            ),
            indent=2,
        )
    )
