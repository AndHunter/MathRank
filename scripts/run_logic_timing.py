"""Twenty randomized, isolated cold/warm timing repeats on dev only."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import psutil
import yaml

from scripts.evaluate_logic_final import budget_metrics
from scripts.label_logic_multisource import namespace, validate_complete
from src.logic.real_data import ast_size, parse_expression
from src.logic.real_index import IncrementalVerifier, SymbolicIndex, compile_expression
from src.logic.strong_index import EnhancedSymbolicIndex, compile_linear_expression
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever

METHODS = ["BM25", "BM25 + cost proxy", "Symbolic v14", "Strong symbolic"]
CACHE_NAMES = {
    "BM25": "bm25.pkl",
    "BM25 + cost proxy": "cost_proxy.pkl",
    "Symbolic v14": "symbolic_v14.pkl",
    "Strong symbolic": "strong_symbolic.pkl",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dev_frame() -> pd.DataFrame:
    return pd.read_parquet(
        ROOT / "data/logic_real/formulas.parquet", filters=[("split", "==", "dev")]
    ).sort_values("formula_id")


def corpus_digest(frame: pd.DataFrame) -> str:
    identity = [
        (row.formula_id, row.source_sha256, row.family_id) for row in frame.itertuples()
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def prepare_cache(config: dict) -> dict:
    cache_dir = ROOT / "data/logic_final/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    frame = dev_frame()
    digest = corpus_digest(frame)
    config_sha = sha256(ROOT / "configs/logic_final.yaml")
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["corpus_sha256"] != digest or old["config_sha256"] != config_sha:
            raise ValueError("Existing timing cache belongs to another corpus/config")
        for name, metadata in old["methods"].items():
            if sha256(cache_dir / CACHE_NAMES[name]) != metadata["pickle_sha256"]:
                raise ValueError("Timing index cache checksum mismatch")
        return old
    originals = {
        row.formula_id: parse_expression(row.original_formula)
        for row in frame.itertuples()
    }
    expressions = {
        row.formula_id: namespace(originals[row.formula_id], row.family_id)
        for row in frame.itertuples()
    }
    ids = frame.formula_id.tolist()
    texts = {name: originals[name].sexpr() for name in ids}
    built = {}
    started = perf_counter()
    bm25 = BM25Retriever(config["bm25_k1"], config["bm25_b"]).fit(
        [Document(name, texts[name]) for name in ids]
    )
    bm25_build_s = perf_counter() - started
    built["BM25"] = (bm25, bm25_build_s)
    started = perf_counter()
    sizes = {name: ast_size(originals[name]) for name in ids}
    built["BM25 + cost proxy"] = (
        (bm25, sizes),
        bm25_build_s + perf_counter() - started,
    )
    old = SymbolicIndex(expressions)
    built["Symbolic v14"] = (old, old.build_seconds)
    strong = EnhancedSymbolicIndex(expressions, dnf_limit=config["strong_dnf_limit"])
    built["Strong symbolic"] = (strong, strong.build_seconds)
    metadata = {}
    for name, (model, build_s) in built.items():
        path = cache_dir / CACHE_NAMES[name]
        with path.open("wb") as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with path.open("rb") as stream:
            pickle.load(stream)
        metadata[name] = {
            "pickle_sha256": sha256(path),
            "bytes": path.stat().st_size,
            "build_s": build_s,
        }
    manifest = {
        "corpus_sha256": digest,
        "config_sha256": config_sha,
        "methods": metadata,
        "purpose": "dev timing cache only",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def child_run(method: str, queries: list[str], config: dict) -> None:
    startup = perf_counter()
    frame = dev_frame()
    row_by_id = frame.set_index("formula_id")
    originals = {
        row.formula_id: parse_expression(row.original_formula)
        for row in frame.itertuples()
    }
    expressions = {
        row.formula_id: namespace(originals[row.formula_id], row.family_id)
        for row in frame.itertuples()
    }
    ids = frame.formula_id.tolist()
    texts = {name: originals[name].sexpr() for name in ids}
    with (ROOT / "data/logic_final/cache" / CACHE_NAMES[method]).open("rb") as stream:
        model = pickle.load(stream)
    startup_ms = (perf_counter() - startup) * 1000
    process = psutil.Process()
    for query_id in queries:
        candidates = [name for name in ids if name != query_id]
        started = perf_counter()
        if method in {"BM25", "BM25 + cost proxy"}:
            bm25 = model if method == "BM25" else model[0]
            hits = bm25.search(texts[query_id], len(ids))
            order = [hit.doc_id for hit in hits if hit.doc_id != query_id]
            if method == "BM25 + cost proxy":
                sizes = model[1]
                score = {hit.doc_id: hit.score for hit in hits}
                query_size = ast_size(
                    parse_expression(row_by_id.loc[query_id, "original_formula"])
                )
                order.sort(
                    key=lambda name: (
                        -(score[name] + config["cost_proxy_score_floor"])
                        / (
                            config["cost_proxy_epsilon"]
                            + (query_size + sizes[name])
                            / config["cost_proxy_ast_divisor"]
                        )
                        ** config["cost_proxy_exponent"],
                        name,
                    )
                )
        else:
            row = row_by_id.loc[query_id]
            fresh = namespace(parse_expression(row.original_formula), row.family_id)
            if method == "Symbolic v14":
                compile_expression(fresh)
            else:
                compile_linear_expression(fresh)
            order = model.rank(query_id, candidates)
        verifier = IncrementalVerifier(expressions[query_id], config["pair_timeout_ms"])
        setup_ms = (perf_counter() - started) * 1000
        trace = []
        for position, doc_id in enumerate(order, 1):
            if (perf_counter() - started) * 1000 >= max(config["time_budgets_ms"]):
                break
            outcome = verifier.check(expressions[doc_id])[0].upper()
            trace.append([position, doc_id, outcome, (perf_counter() - started) * 1000])
        elapsed_ms = (perf_counter() - started) * 1000
        print(
            json.dumps(
                {
                    "query_id": query_id,
                    "setup_ms": setup_ms,
                    "elapsed_ms": elapsed_ms,
                    "startup_ms": startup_ms,
                    "rss_mb": process.memory_info().rss / 2**20,
                    "trace": trace,
                }
            ),
            flush=True,
        )


def selected_queries(
    config: dict, qrels: pd.DataFrame, frame: pd.DataFrame
) -> list[str]:
    ids = frame.formula_id.tolist()
    validate_complete(qrels, ids)
    if (qrels.status == "UNKNOWN").any():
        raise ValueError("Timing dev qrels contain UNKNOWN")
    positive = set(qrels.loc[qrels.status == "UNSAT", "query_id"])
    result = []
    for _, group in frame.groupby("origin_family", sort=True):
        names = sorted(positive & set(group.formula_id))
        if len(names) < config["timing_dev_queries_per_origin"]:
            raise ValueError("Insufficient positive queries in dev origin")
        result.extend(names[: config["timing_dev_queries_per_origin"]])
    if len(result) != 20:
        raise ValueError("Preregistered timing subset is not 20 queries")
    return result


def run_repeats(config: dict, *, max_repetitions: int | None = None) -> None:
    manifest = prepare_cache(config)
    qrels = pd.read_parquet(ROOT / "data/logic_multisource/native_qrels.parquet")
    frame = dev_frame()
    queries = selected_queries(config, qrels, frame)
    pair_status = {(row.query_id, row.doc_id): row.status for row in qrels.itertuples()}
    positives = (
        qrels[qrels.status == "UNSAT"].groupby("query_id").doc_id.apply(set).to_dict()
    )
    report = ROOT / "reports/logic/timing_repeats.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    prior = pd.read_csv(report) if report.exists() else pd.DataFrame()
    done = (
        set(zip(prior.repetition, prior.method, strict=True))
        if not prior.empty
        else set()
    )
    output = ROOT / "data/logic_final/timing_per_query.jsonl"
    repetitions = (
        min(config["timing_repetitions"], max_repetitions)
        if max_repetitions
        else config["timing_repetitions"]
    )
    for repetition in range(repetitions):
        method_order = METHODS.copy()
        random.Random(config["timing_method_order_seed"] + repetition).shuffle(
            method_order
        )
        query_order = queries.copy()
        random.Random(config["timing_method_order_seed"] + 10000 + repetition).shuffle(
            query_order
        )
        for position, method in enumerate(method_order, 1):
            if (repetition, method) in done:
                continue
            started = perf_counter()
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_logic_timing.py"),
                    "--child-method",
                    method,
                    "--queries",
                    json.dumps(query_order),
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            samples = []
            cold_ms = None
            assert process.stdout is not None
            for line in process.stdout:
                sample = json.loads(line)
                if cold_ms is None:
                    cold_ms = (perf_counter() - started) * 1000
                samples.append(sample)
            error = process.stderr.read() if process.stderr else ""
            exit_code = process.wait()
            if exit_code != 0 or len(samples) != len(query_order) or cold_ms is None:
                raise RuntimeError(
                    f"Timing worker failed {method} repetition {repetition}: {error[-500:]}"
                )
            rows = []
            for sample_no, sample in enumerate(samples):
                query_id = sample["query_id"]
                if query_id != query_order[sample_no]:
                    raise ValueError("Timing query order changed")
                verified = 0
                trace = []
                for rank, doc_id, outcome, elapsed in sample["trace"]:
                    if pair_status[query_id, doc_id] != outcome:
                        raise AssertionError(
                            "Timing solver outcome changed from complete dev qrels"
                        )
                    verified += outcome == "UNSAT"
                    trace.append((rank, elapsed, verified))
                for budget in config["time_budgets_ms"]:
                    recall, latency, accepted, attempted = budget_metrics(
                        trace, sample["setup_ms"], budget, len(positives[query_id])
                    )
                    rows.append(
                        {
                            "repetition": repetition,
                            "method": method,
                            "method_position": position,
                            "method_order": ">".join(method_order),
                            "query_id": query_id,
                            "query_position": sample_no,
                            "budget_ms": budget,
                            "verified_recall": recall,
                            "latency_ms": latency,
                            "setup_ms": sample["setup_ms"],
                            "accepted_calls": accepted,
                            "attempted_calls": attempted,
                            "cold_start_ms": cold_ms if sample_no == 0 else None,
                            "startup_ms": sample["startup_ms"]
                            if sample_no == 0
                            else None,
                            "rss_mb": sample["rss_mb"],
                        }
                    )
            with output.open("a", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            record = pd.DataFrame(rows)
            summary = record.groupby("budget_ms", as_index=False).apply(
                lambda group: pd.Series(
                    {
                        "warm_verified_recall": group.iloc[1:].verified_recall.mean(),
                        "warm_p50_latency_ms": group.iloc[1:].latency_ms.median(),
                        "warm_p95_latency_ms": group.iloc[1:].latency_ms.quantile(0.95),
                        "cold_start_ms": cold_ms,
                        "cold_first_request_ms": group.iloc[0].latency_ms,
                        "cold_first_recall": group.iloc[0].verified_recall,
                        "warm_mean_calls": group.iloc[1:].accepted_calls.mean(),
                        "peak_rss_mb": group.rss_mb.max(),
                    }
                ),
                include_groups=False,
            )
            summary["repetition"] = repetition
            summary["method"] = method
            summary["method_position"] = position
            summary["method_order"] = ">".join(method_order)
            summary["corpus_sha256"] = manifest["corpus_sha256"]
            summary.to_csv(
                report,
                mode="a",
                header=not report.exists(),
                index=False,
                lineterminator="\n",
            )
            print(
                f"timing repetition {repetition + 1}/{repetitions}: {method}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-repetitions", type=int)
    parser.add_argument("--child-method", choices=METHODS)
    parser.add_argument("--queries")
    args = parser.parse_args()
    config = yaml.safe_load(
        (ROOT / "configs/logic_final.yaml").read_text(encoding="utf-8")
    )
    if args.child_method:
        child_run(args.child_method, json.loads(args.queries), config)
    elif args.prepare:
        print(json.dumps(prepare_cache(config), indent=2))
    elif args.run:
        run_repeats(config, max_repetitions=args.max_repetitions)
    else:
        parser.error("Choose --prepare or --run")
