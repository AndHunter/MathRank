"""One-shot sealed SMT-LIB validation and complete directional labelling.

Run only after the committed Stage 16 preregistration. Raw test formulas and
pair tables remain ignored; compact counts and checksums are report artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml
import zstandard

from scripts.label_logic_multisource import namespace, validate_family_sorts
from src.logic.real_data import parse_expression
from src.logic.real_index import IncrementalVerifier

VALIDATE_CHILD = """
import json,sys,time,z3
try:
    assertions=list(z3.parse_smt2_string(sys.stdin.read()))
    expression=z3.And(*assertions)
    timeout_ms=int(sys.argv[1])
    solver=z3.Solver(); solver.set(timeout=timeout_ms); solver.add(expression)
    t=time.perf_counter(); status=str(solver.check()); sat_ms=(time.perf_counter()-t)*1000
    opposite='NOT_RUN'; opposite_ms=0.0
    if status=='sat':
        solver=z3.Solver(); solver.set(timeout=timeout_ms); solver.add(z3.Not(expression))
        t=time.perf_counter(); opposite=str(solver.check()); opposite_ms=(time.perf_counter()-t)*1000
    print(json.dumps(dict(status=status,opposite_status=opposite,sat_ms=sat_ms,
        opposite_ms=opposite_ms,assertions=len(assertions))),flush=True)
except Exception as error:
    print(json.dumps(dict(error=type(error).__name__)),flush=True)
"""

PAIR_CHILD = """
import json,sys,time,z3
payload=json.load(sys.stdin)
def namespace(expr,prefix):
    stack=[expr]; seen=set(); variables=[]
    while stack:
        node=stack.pop()
        if node.get_id() in seen:continue
        seen.add(node.get_id())
        if z3.is_const(node) and node.decl().kind()==z3.Z3_OP_UNINTERPRETED:
            variables.append(node)
        else:stack.extend(node.children())
    return z3.substitute(expr,*[(v,z3.Const(prefix+'::'+str(v),v.sort())) for v in variables]) if variables else expr
query=namespace(z3.And(*z3.parse_smt2_string(payload['query'])),payload['query_id'])
solver=z3.Solver(); solver.set(timeout=payload['timeout_ms']); solver.add(query)
for doc_id,text in payload['documents']:
    doc=namespace(z3.And(*z3.parse_smt2_string(text)),doc_id)
    started=time.perf_counter(); solver.push(); solver.add(z3.Not(doc))
    conversion_ms=(time.perf_counter()-started)*1000
    started=time.perf_counter(); outcome=str(solver.check()); solve_ms=(time.perf_counter()-started)*1000
    counterexample=False
    if outcome=='sat':
        model=solver.model()
        counterexample=z3.is_true(model.eval(query,model_completion=True)) and z3.is_false(model.eval(doc,model_completion=True))
        if not counterexample:raise RuntimeError('counterexample failed replay')
    solver.pop()
    print(json.dumps(dict(doc_id=doc_id,status=outcome.upper(),conversion_ms=conversion_ms,
        solve_ms=solve_ms,has_counterexample=counterexample)),flush=True)
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes())


def validate_source(
    formula: str, wall_timeout_s: float, solver_timeout_ms: int
) -> dict:
    try:
        process = subprocess.run(
            [sys.executable, "-c", VALIDATE_CHILD, str(solver_timeout_ms)],
            input=formula.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=wall_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "WALL_TIMEOUT"}
    if process.returncode != 0:
        return {"error": "CHILD_FAILED"}
    try:
        return json.loads(process.stdout.decode())
    except json.JSONDecodeError:
        return {"error": "INVALID_CHILD_OUTPUT"}


def load_smpt(config: dict) -> pd.DataFrame:
    seal_path = ROOT / "data/logic_real/test_seal.json"
    if file_sha256(seal_path) != config["stage14_test_seal_sha256"]:
        raise ValueError("Stage 14 sealed test checksum changed")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    frame = pd.read_parquet(
        ROOT / "data/logic_real/formulas.parquet", filters=[("split", "==", "test")]
    ).sort_values("formula_id")
    expected = {row["formula_id"]: row["source_sha256"] for row in seal["formulas"]}
    if len(frame) != len(expected) or set(frame.formula_id) != set(expected):
        raise ValueError("SMPT sealed IDs do not match prepared formulas")
    for row in frame.itertuples():
        if row.source_sha256 != expected[row.formula_id]:
            raise ValueError("SMPT sealed source hash mismatch")
        if sha256(row.original_formula.encode()) != row.source_sha256:
            raise ValueError("SMPT decoded formula differs from sealed source bytes")
    validate_family_sorts(frame)
    dev = pd.read_parquet(
        ROOT / "data/logic_real/formulas.parquet",
        filters=[("split", "in", ["dev", "train"])],
        columns=["normalized_hash"],
    )
    if set(frame.normalized_hash) & set(dev.normalized_hash):
        raise ValueError("Normalized duplicate crosses SMPT test boundary")
    return frame


def load_dartagnan(config: dict) -> pd.DataFrame:
    seal_path = ROOT / "data/logic_multisource/unseen_source_test_seal.json"
    if file_sha256(seal_path) != config["stage15_dartagnan_seal_sha256"]:
        raise ValueError("Dartagnan seal checksum changed")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    formulas = seal["formulas"][: config["dartagnan_max_files"]]
    wanted = {row["source_path"]: row for row in formulas}
    found = {}
    archive_path = ROOT / config["archives"]["QF_LIA"]
    if file_sha256(archive_path) != seal["archive_sha256"]:
        raise ValueError("SMT-LIB archive checksum changed")
    with archive_path.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    if member.name not in wanted or not member.isfile():
                        continue
                    body = archive.extractfile(member).read()
                    if sha256(body) != wanted[member.name]["source_sha256"]:
                        raise ValueError("Dartagnan source checksum mismatch")
                    found[member.name] = body.decode("utf-8", errors="replace")
    if set(found) != set(wanted):
        raise ValueError("Dartagnan sealed file missing from archive")
    rows = []
    for row in formulas:
        path = row["source_path"]
        rows.append(
            {
                "formula_id": sha256(path.encode())[:20],
                "family_id": path,  # one independent source program per file
                "origin_family": "20210219-Dartagnan",
                "source_path": path,
                "source_sha256": row["source_sha256"],
                "original_formula": found[path],
                "logic": row["logic"],
                "licence": row["licence"],
            }
        )
    return pd.DataFrame(rows)


def validate_formulas(frame: pd.DataFrame, config: dict, output: Path) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples():
        result = validate_source(
            row.original_formula,
            config["hard_wall_timeout_s"],
            config["source_validation_timeout_ms"],
        )
        eligible = (
            result.get("status") == "sat" and result.get("opposite_status") == "sat"
        )
        rows.append(
            {
                "formula_id": row.formula_id,
                "source_path": row.source_path,
                "eligible": eligible,
                **result,
            }
        )
    validation = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(validation.to_csv(index=False, lineterminator="\n").encode())
    return validation


def label_smpt(frame: pd.DataFrame, config: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    validation = validate_formulas(
        frame, config, ROOT / "reports/logic/final_smpt_validation.csv"
    )
    eligible = frame[
        frame.formula_id.isin(validation.loc[validation.eligible, "formula_id"])
    ]
    ids = sorted(eligible.formula_id)
    if len(ids) < 2:
        return {
            "eligible_formulas": len(ids),
            "complete": False,
            "reason": "too_few_validated_formulas",
        }
    exprs = {
        row.formula_id: namespace(parse_expression(row.original_formula), row.family_id)
        for row in eligible.itertuples()
    }
    checkpoint = output / "smpt_qrels.parquet"
    prior = pd.read_parquet(checkpoint) if checkpoint.exists() else pd.DataFrame()
    done = set(prior.query_id) if not prior.empty else set()
    chunks = [prior] if not prior.empty else []
    started = perf_counter()
    for query_id in ids:
        if query_id in done:
            continue
        if perf_counter() - started > 600:
            break
        verifier = IncrementalVerifier(exprs[query_id], config["pair_timeout_ms"])
        rows = []
        for doc_id in ids:
            if doc_id == query_id:
                continue
            status, conversion, solve, model, counterexample = verifier.check(
                exprs[doc_id]
            )
            rows.append(
                {
                    "query_id": query_id,
                    "doc_id": doc_id,
                    "status": status.upper(),
                    "conversion_ms": conversion,
                    "solve_ms": solve,
                    "model_ms": model,
                    "has_counterexample": counterexample,
                }
            )
        chunks.append(pd.DataFrame(rows))
        if len(chunks) % 10 == 0:
            pd.concat(chunks, ignore_index=True).to_parquet(checkpoint, index=False)
            print(f"SMPT labelled {len(done) + len(chunks) - 1}/{len(ids)}", flush=True)
    qrels = pd.concat(chunks, ignore_index=True)
    qrels.to_parquet(checkpoint, index=False)
    expected = len(ids) * (len(ids) - 1)
    complete = (
        len(qrels) == expected and not qrels.duplicated(["query_id", "doc_id"]).any()
    )
    positive = qrels[qrels.status == "UNSAT"]
    unknown_queries = set(qrels.loc[qrels.status == "UNKNOWN", "query_id"])
    positive_queries = set(positive.query_id) - unknown_queries
    summary = {
        "initial_formulas": len(frame),
        "eligible_formulas": len(ids),
        "expected_pairs": expected,
        "checked_pairs": len(qrels),
        "complete": complete,
        "status_counts": qrels.status.value_counts().to_dict(),
        "fully_decided_positive_queries": len(positive_queries),
        "eligible_for_metrics": complete
        and len(positive_queries) >= config["test_min_evaluable_positive_queries"],
        "qrels_sha256": file_sha256(checkpoint),
        "validation_sha256": file_sha256(
            ROOT / "reports/logic/final_smpt_validation.csv"
        ),
    }
    (output / "smpt_label_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def label_dartagnan(frame: pd.DataFrame, config: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    validation = validate_formulas(
        frame, config, ROOT / "reports/logic/final_dartagnan_validation.csv"
    )
    eligible = frame[
        frame.formula_id.isin(validation.loc[validation.eligible, "formula_id"])
    ]
    eligible.to_parquet(output / "dartagnan_eligible.parquet", index=False)
    ids = eligible.formula_id.tolist()
    rows = []
    started = perf_counter()
    for query in eligible.itertuples():
        if (
            perf_counter() - started > 120
            or len(rows) >= config["dartagnan_max_pair_checks"]
        ):
            break
        documents = [
            (row.formula_id, row.original_formula)
            for row in eligible.itertuples()
            if row.formula_id != query.formula_id
        ]
        payload = {
            "query": query.original_formula,
            "query_id": query.formula_id,
            "documents": documents,
            "timeout_ms": config["pair_timeout_ms"],
        }
        try:
            process = subprocess.run(
                [sys.executable, "-c", PAIR_CHILD],
                input=json.dumps(payload).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=config["hard_wall_timeout_s"],
                check=False,
            )
            if process.returncode == 0:
                for line in process.stdout.decode().splitlines():
                    result = json.loads(line)
                    rows.append({"query_id": query.formula_id, **result})
        except subprocess.TimeoutExpired:
            pass
    qrels = pd.DataFrame(
        rows,
        columns=[
            "query_id",
            "doc_id",
            "status",
            "conversion_ms",
            "solve_ms",
            "has_counterexample",
        ],
    )
    path = output / "dartagnan_qrels.parquet"
    qrels.to_parquet(path, index=False)
    expected = len(ids) * (len(ids) - 1)
    complete = (
        len(qrels) == expected and not qrels.duplicated(["query_id", "doc_id"]).any()
    )
    positives = set(qrels.loc[qrels.status == "UNSAT", "query_id"])
    unknown_queries = set(qrels.loc[qrels.status == "UNKNOWN", "query_id"])
    summary = {
        "initial_formulas": len(frame),
        "eligible_formulas": len(ids),
        "expected_pairs": expected,
        "checked_pairs": len(qrels),
        "complete": complete,
        "status_counts": qrels.status.value_counts().to_dict(),
        "fully_decided_positive_queries": len(positives - unknown_queries)
        if complete
        else 0,
        "eligible_for_metrics": complete
        and len(positives - unknown_queries)
        >= config["test_min_evaluable_positive_queries"],
        "qrels_sha256": file_sha256(path),
        "validation_sha256": file_sha256(
            ROOT / "reports/logic/final_dartagnan_validation.csv"
        ),
        "variable_mapping": "disjoint per source file; no cross-program identity asserted",
    }
    (output / "dartagnan_label_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["smpt", "dartagnan"], required=True)
    args = parser.parse_args()
    config = yaml.safe_load(
        (ROOT / "configs/logic_final.yaml").read_text(encoding="utf-8")
    )
    output = ROOT / "data/logic_final"
    if args.dataset == "smpt":
        result = label_smpt(load_smpt(config), config, output)
    else:
        result = label_dartagnan(load_dartagnan(config), config, output)
    print(json.dumps(result, indent=2))
