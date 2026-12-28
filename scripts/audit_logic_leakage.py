"""Exhaustive cross-split implication audit for the 300-formula pilot."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.logic.expressions import Formula
from src.logic.verifier import Verifier


def main() -> None:
    frame = pd.read_parquet(ROOT / "data/logic/formulas.parquet")
    formula_sha256 = hashlib.sha256(
        (ROOT / "data/logic/formulas.parquet").read_bytes()
    ).hexdigest()
    records = frame.to_dict("records")
    verifier = Verifier(timeout_ms=1000, cache_capacity=1000)
    checked = 0
    overlaps = []
    start = perf_counter()
    for left in records:
        a = Formula(left["text"], left["logic"])
        for right in records:
            if left["split"] == right["split"] or left["logic"] != right["logic"]:
                continue
            checked += 1
            b = Formula(right["text"], right["logic"])
            if verifier.implies(a, b).status == "unsat":
                overlaps.append(
                    {
                        "query_id": left["formula_id"],
                        "doc_id": right["formula_id"],
                        "query_split": left["split"],
                        "doc_split": right["split"],
                    }
                )
    report = {
        "formulas_sha256": formula_sha256,
        "checked_directed_cross_split_pairs": checked,
        "positive_cross_split_implications": len(overlaps),
        "examples": overlaps[:20],
        "seconds": perf_counter() - start,
    }
    path = ROOT / "reports/logic/leakage_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    if overlaps:
        raise SystemExit("Cross-split semantic overlap detected")


if __name__ == "__main__":
    main()
