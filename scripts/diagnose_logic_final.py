"""Dev-only diagnostic of an unused symbolic query-signature compilation.

This never reads sealed test labels and does not replace frozen results.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from scripts.evaluate_logic_final import budget_metrics
from scripts.label_logic_multisource import namespace
from scripts.run_logic_timing import dev_frame, selected_queries
from src.logic.real_data import parse_expression
from src.logic.real_index import IncrementalVerifier, compile_expression
from src.logic.strong_index import compile_linear_expression


def diagnose() -> dict:
    config = yaml.safe_load(
        (ROOT / "configs/logic_final.yaml").read_text(encoding="utf-8")
    )
    frame = dev_frame()
    by_id = frame.set_index("formula_id")
    qrels = pd.read_parquet(ROOT / "data/logic_multisource/native_qrels.parquet")
    queries = selected_queries(config, qrels, frame)
    ids = frame.formula_id.tolist()
    expressions = {
        row.formula_id: namespace(parse_expression(row.original_formula), row.family_id)
        for row in frame.itertuples()
    }
    outcomes = qrels.set_index(["query_id", "doc_id"]).status
    positives = (
        qrels[qrels.status == "UNSAT"].groupby("query_id").doc_id.apply(set).to_dict()
    )
    records = []
    for method, cache_name, compile_fn in (
        ("Symbolic v14", "symbolic_v14.pkl", compile_expression),
        ("Strong symbolic", "strong_symbolic.pkl", compile_linear_expression),
    ):
        with (ROOT / "data/logic_final/cache" / cache_name).open("rb") as stream:
            index = pickle.load(stream)
        for query_id in queries:
            row = by_id.loc[query_id]
            candidates = [name for name in ids if name != query_id]
            started = perf_counter()
            fresh = namespace(parse_expression(row.original_formula), row.family_id)
            order = index.rank(query_id, candidates)
            verifier = IncrementalVerifier(
                expressions[query_id], config["pair_timeout_ms"]
            )
            setup_ms = (perf_counter() - started) * 1000
            trace = []
            found = 0
            for position, doc_id in enumerate(order, 1):
                if (perf_counter() - started) * 1000 >= 100:
                    break
                status = verifier.check(expressions[doc_id])[0].upper()
                if status != outcomes.loc[(query_id, doc_id)]:
                    raise AssertionError(
                        "Dev diagnostic solver changed from complete qrels"
                    )
                found += status == "UNSAT"
                trace.append((position, (perf_counter() - started) * 1000, found))
            # The frozen harness compiled `fresh` and discarded the result before
            # rank(query_id); this confirms that omission cannot change ranking.
            compile_fn(fresh)
            if order != index.rank(query_id, candidates):
                raise AssertionError("Unused signature changed the frozen ranking")
            for budget in config["time_budgets_ms"]:
                recall, latency, accepted, attempted = budget_metrics(
                    trace, setup_ms, budget, len(positives[query_id])
                )
                records.append(
                    {
                        "query_id": query_id,
                        "origin_family": row.origin_family,
                        "method": method,
                        "budget_ms": budget,
                        "verified_recall": recall,
                        "latency_ms": latency,
                        "setup_ms": setup_ms,
                        "accepted_calls": accepted,
                        "attempted_calls": attempted,
                        "diagnostic_only": True,
                    }
                )
    output = ROOT / "reports/logic/unused_signature_diagnostic.csv"
    pd.DataFrame(records).to_csv(output, index=False, lineterminator="\n")
    at20 = pd.DataFrame(records).query("budget_ms == 20")
    return {
        "queries": len(queries),
        "scope": "dev only, one run, not confirmatory",
        "verified_recall_at_20_ms": at20.groupby("method")
        .verified_recall.mean()
        .to_dict(),
        "median_setup_ms": at20.groupby("method").setup_ms.median().to_dict(),
        "ranking_unchanged_after_unused_compilation": True,
    }


if __name__ == "__main__":
    print(json.dumps(diagnose(), indent=2))
