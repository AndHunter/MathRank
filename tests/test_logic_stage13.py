"""Mathematical and data integrity checks for Stage 13."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.logic.expressions import Formula
from src.logic.parser import FormulaSyntaxError, parse_formula
from src.logic.relations import Relation, classify
from src.logic.symbolic import bounds_implies, compile_formula, compiled_implies
from src.logic.verifier import Verifier


def f(text: str, logic: str = "QF_LIA") -> Formula:
    return Formula(text, logic)


def test_direction_and_counterexample() -> None:
    verifier = Verifier()
    result = verifier.relation(f("x >= 3"), f("x >= 2"))
    assert result.relation == Relation.FORWARD
    assert result.reverse.counterexample is not None
    assert int(result.reverse.counterexample["x"]) == 2
    assert verifier.relation(f("x >= 2"), f("x >= 3")).relation == Relation.REVERSE


def test_equivalence_incomparable_and_transitivity() -> None:
    verifier = Verifier()
    assert verifier.relation(f("x > 2"), f("x >= 3")).relation == Relation.EQUIVALENT
    assert verifier.relation(f("x >= 2"), f("x <= 2")).relation == Relation.INCOMPARABLE
    a, b, c = f("x >= 4"), f("x >= 3"), f("x >= 2")
    assert all(
        verifier.implies(left, right).status == "unsat"
        for left, right in ((a, b), (b, c), (a, c))
    )
    assert (
        verifier.relation(f("x > 2", "QF_LRA"), f("x >= 3", "QF_LRA")).relation
        == Relation.REVERSE
    )


def test_degenerate_cases_are_separately_identified() -> None:
    verifier = Verifier()
    assert verifier.degeneracy(f("x > 2 and x < 2")) == "CONTRADICTION"
    assert verifier.degeneracy(f("x < 2 or x >= 2")) == "TAUTOLOGY"
    assert verifier.implies(f("False"), f("x > 0")).status == "unsat"


def test_parser_rejects_non_linear_and_code() -> None:
    for text in (
        "__import__('os').system('x')",
        "x * y > 0",
        "x**2 > 0",
        "x / 2 > 0",
        "x[0] > 0",
    ):
        with pytest.raises(FormulaSyntaxError):
            parse_formula(f(text))
    with pytest.raises(ValueError):
        Verifier().implies(f("x > 0"), f("x > 0", "QF_LRA"))


def test_unknown_is_not_incomparable() -> None:
    assert classify("unknown", "sat") == Relation.UNKNOWN
    assert classify("unsat", "unknown") == Relation.UNKNOWN


def test_verifier_preserves_solver_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import z3

    monkeypatch.setattr(z3.Solver, "check", lambda self: z3.unknown)
    verifier = Verifier()
    assert verifier.relation(f("x >= 2"), f("x >= 1")).relation == Relation.UNKNOWN


def test_normalized_bounds_are_sound_on_generated_family() -> None:
    from scripts.run_logic_feasibility import make_family

    verifier = Verifier()
    for logic in ("QF_LIA", "QF_LRA"):
        formulas = [f(row["text"], logic) for row in make_family(4, logic, False)]
        for left in formulas:
            for right in formulas:
                if bounds_implies(left, right):
                    assert verifier.implies(left, right).status == "unsat"
                assert compiled_implies(
                    compile_formula(left), compile_formula(right)
                ) == bounds_implies(left, right)


def test_persisted_dataset_has_complete_qrels_and_group_splits() -> None:
    root = Path(__file__).resolve().parents[1] / "data/logic"
    if not (root / "manifest.json").exists():
        pytest.skip("Run Stage 13 feasibility script first")
    import pandas as pd

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    formulas = pd.read_parquet(root / "formulas.parquet")
    qrels = pd.read_parquet(root / "retrieval_qrels.parquet")
    assert len(formulas) == 300
    assert sum(manifest["summary"]["pairs_per_split"].values()) == 3300
    assert formulas.groupby("family_id").split.nunique().max() == 1
    test = formulas[formulas.split == "test"]
    expected = {
        (a.formula_id, b.formula_id)
        for a in test.itertuples()
        for b in test.itertuples()
        if a.formula_id != b.formula_id and a.logic == b.logic
    }
    assert set(zip(qrels.query_id, qrels.doc_id, strict=True)) == expected
    assert not qrels.duplicated(["query_id", "doc_id"]).any()
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    audit_path = root.parents[1] / "reports/logic/leakage_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["formulas_sha256"] == manifest["files"]["formulas.parquet"]
    assert audit["checked_directed_cross_split_pairs"] > 0
    assert audit["positive_cross_split_implications"] == 0


def test_generator_is_deterministic() -> None:
    from scripts.run_logic_feasibility import make_family

    assert make_family(7, "QF_LIA", True) == make_family(7, "QF_LIA", True)
