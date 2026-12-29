"""Wall-clock-bounded feasibility checks for external dev source files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

CHILD = """
import json,sys,time,z3
body=sys.stdin.read()
start=time.perf_counter()
try:
    assertions=list(z3.parse_smt2_string(body))
    expr=z3.And(*assertions)
    parse_ms=(time.perf_counter()-start)*1000
    solver=z3.Solver(); solver.set(timeout=700); solver.add(expr)
    start=time.perf_counter(); status=str(solver.check()); solve_ms=(time.perf_counter()-start)*1000
    solver=z3.Solver(); solver.set(timeout=700); solver.add(z3.Not(expr))
    start=time.perf_counter(); opposite=str(solver.check()); opposite_ms=(time.perf_counter()-start)*1000
    print(json.dumps(dict(parse_ms=parse_ms, solve_ms=solve_ms, status=status,
        opposite_status=opposite, opposite_ms=opposite_ms,
        assertion_count=len(assertions))))
except Exception as error:
    print(json.dumps(dict(error=type(error).__name__)))
"""


def probe(path: Path, output: Path, wall_timeout_s: float = 3.0) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    rows = []
    for row in frame.itertuples():
        fields = {
            "source_generator": row.source_generator,
            "source_path": row.source_path,
            "source_sha256": row.source_sha256,
            "bytes": row.bytes,
            "error": "",
        }
        try:
            process = subprocess.run(
                [sys.executable, "-c", CHILD],
                input=row.original_formula.encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=wall_timeout_s,
                check=False,
            )
            fields.update(
                json.loads(process.stdout.decode())
                if process.returncode == 0
                else {"error": "CHILD_FAILED"}
            )
        except subprocess.TimeoutExpired:
            fields["error"] = "WALL_TIMEOUT"
        rows.append(fields)
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(result.to_csv(index=False, lineterminator="\n").encode())
    return result


if __name__ == "__main__":
    result = probe(
        ROOT / "data/logic_multisource/external_dev_sources.parquet",
        ROOT / "reports/logic/multisource_source_probe.csv",
    )
    print(
        result.groupby("source_generator")[["status", "opposite_status", "error"]]
        .agg(lambda x: x.value_counts(dropna=False).to_dict())
        .to_string()
    )
    lra = probe(
        ROOT / "data/logic_multisource/external_lra_candidates.parquet",
        ROOT / "reports/logic/multisource_lra_probe.csv",
    )
    print("QF_LRA candidate status:", lra.status.value_counts(dropna=False).to_dict())
