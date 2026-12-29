"""Frozen final-audit harness guards, using synthetic formulas only."""

from __future__ import annotations

import json
import subprocess
import sys

from scripts.evaluate_logic_final import budget_metrics, retrieval_metrics
from scripts.label_logic_final import PAIR_CHILD, validate_source


def test_source_validation_distinguishes_degeneracy() -> None:
    ordinary = "(set-logic QF_LIA) (declare-const x Int) (assert (> x 0))"
    tautology = (
        "(set-logic QF_LIA) (declare-const x Int) (assert (or (> x 0) (<= x 0)))"
    )
    assert validate_source(ordinary, 3.0, 700)["status"] == "sat"
    assert validate_source(ordinary, 3.0, 700)["opposite_status"] == "sat"
    assert validate_source(tautology, 3.0, 700)["opposite_status"] == "unsat"


def test_independent_source_files_do_not_share_variable_identity() -> None:
    body = "(set-logic QF_LIA) (declare-const x Int) (assert (> x 0))"
    payload = {
        "query_id": "source-one",
        "query": body,
        "documents": [["source-two", body]],
        "timeout_ms": 700,
    }
    result = subprocess.run(
        [sys.executable, "-c", PAIR_CHILD],
        input=json.dumps(payload).encode(),
        capture_output=True,
        timeout=3,
        check=True,
    )
    outcome = json.loads(result.stdout.decode())
    assert outcome["status"] == "SAT"
    assert outcome["has_counterexample"]


def test_frozen_metrics_charge_overrun_without_credit() -> None:
    trace = [(1, 4.0, 1), (2, 8.0, 1)]
    assert budget_metrics(trace, 2.0, 5, 2) == (0.5, 8.0, 1, 2)
    assert budget_metrics(trace, 6.0, 5, 2) == (0.0, 6.0, 0, 0)
    assert retrieval_metrics(["bad", "good", "other"], {"good"}) == {
        "hit_at_1": 0.0,
        "recall_at_5": 1.0,
        "recall_at_10": 1.0,
        "recall_at_100": 1.0,
        "mrr_at_10": 0.5,
    }
