"""Read-only development profile of the frozen strong symbolic method."""

from __future__ import annotations

import cProfile
import io
import json
import pickle
import pstats
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from scripts.label_logic_multisource import namespace
from scripts.run_logic_timing import dev_frame, selected_queries
from src.logic.real_data import parse_expression
from src.logic.real_index import IncrementalVerifier
from src.logic.strong_index import compile_linear_expression, dnf_clauses


def flat_atoms(expr) -> list:
    import z3

    if z3.is_and(expr):
        return [atom for child in expr.children() for atom in flat_atoms(child)]
    return [expr]


def portable_profile_text(value: str) -> str:
    """Keep function timings while removing machine-specific Python/source roots."""
    for root, label in ((str(ROOT), "."), (sys.base_prefix, "<python>")):
        value = value.replace(root + "\\", label + "\\")
        value = value.replace(root + "/", label + "/")
    return value


def profile() -> dict:
    config = yaml.safe_load(
        (ROOT / "configs/logic_final.yaml").read_text(encoding="utf-8")
    )
    frame = dev_frame()
    rows_by_id = frame.set_index("formula_id")
    qrels = pd.read_parquet(ROOT / "data/logic_multisource/native_qrels.parquet")
    queries = selected_queries(config, qrels, frame)
    ids = frame.formula_id.tolist()
    expressions = {
        row.formula_id: namespace(parse_expression(row.original_formula), row.family_id)
        for row in frame.itertuples()
    }
    with (ROOT / "data/logic_final/cache/strong_symbolic.pkl").open("rb") as stream:
        index = pickle.load(stream)
    records = []
    rank_profiler = cProfile.Profile()
    for query_id in queries:
        row = rows_by_id.loc[query_id]
        started = perf_counter()
        fresh = parse_expression(row.original_formula)
        parse_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        fresh = namespace(fresh, row.family_id)
        namespace_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        compile_linear_expression(fresh)
        signature_ms = (perf_counter() - started) * 1000
        candidates = [name for name in ids if name != query_id]
        started = perf_counter()
        rank_profiler.enable()
        order = index.rank(query_id, candidates)
        rank_profiler.disable()
        rank_ms = (perf_counter() - started) * 1000
        direct_proofs = sum(
            bool(index.proof_cache.get((query_id, name), False)) for name in candidates
        )
        started = perf_counter()
        for atom in flat_atoms(fresh):
            atom.sexpr()
        exact_serialize_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        branches = dnf_clauses(fresh, config["strong_dnf_limit"])
        dnf_expand_ms = (perf_counter() - started) * 1000
        verifier = IncrementalVerifier(expressions[query_id], config["pair_timeout_ms"])
        started = perf_counter()
        checks = 0
        confirmed = 0
        for doc_id in order:
            if (perf_counter() - started) * 1000 >= 100:
                break
            outcome = verifier.check(expressions[doc_id])[0]
            checks += 1
            confirmed += outcome == "unsat"
        verify_ms = (perf_counter() - started) * 1000
        records.append(
            {
                "query_id": query_id,
                "origin_family": row.origin_family,
                "source_bytes": len(row.original_formula.encode()),
                "ast_size": row.ast_size,
                "parse_ms": parse_ms,
                "namespace_ms": namespace_ms,
                "signature_ms": signature_ms,
                "rank_ms": rank_ms,
                "direct_proofs": direct_proofs,
                "exact_serialize_diagnostic_ms": exact_serialize_ms,
                "dnf_expand_diagnostic_ms": dnf_expand_ms,
                "dnf_branches": len(branches) if branches is not None else -1,
                "verify_ms": verify_ms,
                "attempted_calls": checks,
                "confirmed": confirmed,
            }
        )
    report = ROOT / "reports/logic"
    report.mkdir(parents=True, exist_ok=True)
    frame_out = pd.DataFrame(records)
    (report / "symbolic_profile_phases.csv").write_bytes(
        frame_out.to_csv(index=False, lineterminator="\n").encode()
    )
    stream = io.StringIO()
    pstats.Stats(rank_profiler, stream=stream).sort_stats("cumulative").print_stats(40)
    (report / "symbolic_profile_top.txt").write_bytes(
        (portable_profile_text(stream.getvalue()).rstrip() + "\n").encode()
    )
    rank_stream = io.StringIO()
    pstats.Stats(rank_profiler, stream=rank_stream).sort_stats("tottime").print_stats(
        60
    )
    (report / "symbolic_rank_profile_top.txt").write_bytes(
        (portable_profile_text(rank_stream.getvalue()).rstrip() + "\n").encode()
    )
    summary = {
        "queries": len(records),
        "median_phase_ms": frame_out[
            ["parse_ms", "namespace_ms", "signature_ms", "rank_ms", "verify_ms"]
        ]
        .median()
        .to_dict(),
        "p95_phase_ms": frame_out[
            ["parse_ms", "namespace_ms", "signature_ms", "rank_ms", "verify_ms"]
        ]
        .quantile(0.95)
        .to_dict(),
        "median_exact_serialize_diagnostic_ms": float(
            frame_out.exact_serialize_diagnostic_ms.median()
        ),
        "direct_proofs_on_selected_queries": int(frame_out.direct_proofs.sum()),
        "max_setup_ms": float(
            (
                frame_out.parse_ms
                + frame_out.namespace_ms
                + frame_out.signature_ms
                + frame_out.rank_ms
            ).max()
        ),
    }
    (report / "symbolic_profile_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(profile(), indent=2))
