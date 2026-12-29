"""Completely SMT-label the unopened-test-free native development pool.

Checkpointing is per query. Source-model variable namespaces are separated so
unrelated benchmark files cannot appear to imply one another by name collision.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
import z3

from src.logic.real_data import parse_expression
from src.logic.real_index import IncrementalVerifier


def namespace(expr: z3.ExprRef, family: str) -> z3.ExprRef:
    """Keep a source model's variables shared only within that source model."""
    stack = [expr]
    seen: set[int] = set()
    variables = []
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            variables.append(node)
        else:
            stack.extend(node.children())
    substitutions = [
        (variable, z3.Const(f"{family}::{variable}", variable.sort()))
        for variable in variables
    ]
    return z3.substitute(expr, *substitutions) if substitutions else expr


def pool_digest(frame: pd.DataFrame, timeout_ms: int) -> str:
    identity = [
        (row.formula_id, row.source_sha256, row.family_id)
        for row in frame.sort_values("formula_id").itertuples()
    ]
    return hashlib.sha256(
        json.dumps({"formulas": identity, "timeout_ms": timeout_ms}).encode()
    ).hexdigest()


def validate_complete(qrels: pd.DataFrame, ids: list[str]) -> None:
    expected = {(q, d) for q in ids for d in ids if q != d}
    observed = list(zip(qrels.query_id, qrels.doc_id, strict=True))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Every non-self pair must have exactly one label")
    if not set(qrels.status).issubset({"SAT", "UNSAT", "UNKNOWN"}):
        raise ValueError("Invalid solver outcome")
    if any((qrels.status == "SAT") != qrels.has_counterexample):
        raise ValueError("SAT counterexample was not replayed")


def validate_family_sorts(frame: pd.DataFrame) -> None:
    signatures: dict[str, dict[str, str]] = {}
    for row in frame.itertuples():
        family = signatures.setdefault(row.family_id, {})
        for name, sort in ast.literal_eval(row.variable_signature):
            previous = family.setdefault(name, sort)
            if previous != sort:
                raise ValueError("Conflicting variable sorts within source model")


def label(config_path: Path, output: Path, *, max_queries: int | None = None) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame = pd.read_parquet(
        ROOT / "data/logic_real/formulas.parquet", filters=[("split", "==", "dev")]
    ).sort_values("formula_id")
    if set(frame.split) != {"dev"} or frame.formula_id.duplicated().any():
        raise ValueError("Stage 14 dev filter or IDs invalid")
    validate_family_sorts(frame)
    ids = frame.formula_id.tolist()
    digest = pool_digest(frame, config["pair_timeout_ms"])
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "native_qrels_manifest.json"
    checkpoint_path = output / "native_qrels.parquet"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["pool_sha256"] != digest:
            raise ValueError("Existing labels belong to a different source pool")
        if checkpoint_path.exists() and old.get("qrels_sha256"):
            observed_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            if old["qrels_sha256"] != observed_sha256:
                raise ValueError("Existing qrels checksum mismatch")
    else:
        manifest_path.write_text(
            json.dumps(
                {
                    "pool_sha256": digest,
                    "namespace": "family_id",
                    "timeout_ms": config["pair_timeout_ms"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    prior = (
        pd.read_parquet(checkpoint_path) if checkpoint_path.exists() else pd.DataFrame()
    )
    done = set(prior.query_id) if not prior.empty else set()
    exprs = {
        row.formula_id: namespace(parse_expression(row.original_formula), row.family_id)
        for row in frame.itertuples()
    }
    families = frame.set_index("formula_id").family_id.to_dict()
    chunks = [prior] if not prior.empty else []
    count = 0
    for query_id in ids:
        if query_id in done:
            continue
        started = perf_counter()
        verifier = IncrementalVerifier(exprs[query_id], config["pair_timeout_ms"])
        rows = []
        for document_id in ids:
            if document_id == query_id:
                continue
            status, conversion, solve, model, counterexample = verifier.check(
                exprs[document_id]
            )
            rows.append(
                {
                    "query_id": query_id,
                    "doc_id": document_id,
                    "query_family": families[query_id],
                    "doc_family": families[document_id],
                    "status": status.upper(),
                    "relation": {
                        "unsat": "IMPLIES",
                        "sat": "DOES_NOT_IMPLY",
                        "unknown": "UNKNOWN",
                    }[status],
                    "conversion_ms": conversion,
                    "solve_ms": solve,
                    "model_ms": model,
                    "has_counterexample": counterexample,
                }
            )
        chunks.append(pd.DataFrame(rows))
        count += 1
        if count % 10 == 0 or count == 1:
            current = pd.concat(chunks, ignore_index=True)
            current.to_parquet(checkpoint_path, index=False)
            print(
                f"labelled {len(done) + count}/{len(ids)} queries, last {perf_counter() - started:.2f}s",
                flush=True,
            )
        if max_queries is not None and count >= max_queries:
            break
    qrels = pd.concat(chunks, ignore_index=True)
    qrels.to_parquet(checkpoint_path, index=False)
    complete = len(set(qrels.query_id)) == len(ids)
    if complete:
        validate_complete(qrels, ids)
    qrels_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if complete:
        manifest_path.write_text(
            json.dumps(
                {
                    "pool_sha256": digest,
                    "namespace": "family_id",
                    "timeout_ms": config["pair_timeout_ms"],
                    "qrels_sha256": qrels_sha256,
                    "pairs": len(qrels),
                    "status_counts": qrels.status.value_counts().to_dict(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    positives = qrels[qrels.status == "UNSAT"]
    return {
        "formulas": len(ids),
        "pairs": len(qrels),
        "complete": complete,
        "status_counts": qrels.status.value_counts().to_dict(),
        "positive_queries": int(positives.query_id.nunique()),
        "positive_within_source_model": int(
            (positives.query_family == positives.doc_family).sum()
        ),
        "qrels_sha256": qrels_sha256,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/logic_multisource.yaml"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/logic_multisource")
    parser.add_argument("--max-queries", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            label(args.config, args.output, max_queries=args.max_queries), indent=2
        )
    )
