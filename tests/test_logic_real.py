"""Soundness and ingestion guards for the real-formula stage."""

from __future__ import annotations

import pytest
import z3

from scripts.run_logic_real import (
    budget_prefix,
    build_qrels,
    validate_qrels,
    validate_type_mapping,
)
from src.logic.real_data import family_from_path, parse_source
from src.logic.real_index import (
    IncrementalVerifier,
    SymbolicIndex,
    compile_expression,
    proves_implication,
)


def test_file_level_licence_and_test_seal() -> None:
    body = b"""(set-logic QF_LIA)
(set-info :license "https://creativecommons.org/licenses/by/4.0/")
(set-info :status sat)
(declare-const x Int)
(assert (> x 0))
(check-sat)
"""
    path = "non-incremental/QF_LIA/example/case/one.smt2"
    assert family_from_path(path) == "example/case"
    assert (
        parse_source(
            path,
            body.replace(b"(set-info :license", b"(set-info :licence"),
            source_record="test",
            timeout_ms=100,
            check=False,
        )
        is None
    )
    sealed = parse_source(path, body, source_record="test", timeout_ms=100, check=False)
    assert sealed is not None
    assert sealed["degeneracy"] == "NOT_CHECKED"
    assert sealed["licence_basis"] == "file_set_info"
    assert sealed["num_variables"] == 1
    assert (
        parse_source(path, body, source_record="test", timeout_ms=100, check=True)[
            "degeneracy"
        ]
        == "ORDINARY"
    )


def test_normalized_linear_proof_is_sound() -> None:
    x = z3.Int("x")
    queries = [x <= 2, x < 3, 2 * x <= 4, z3.And(x >= 0, x <= 2)]
    documents = [x <= 3, x <= 2, x < 2, x >= -1, x == 2]
    for query in queries:
        for document in documents:
            if proves_implication(
                compile_expression(query), compile_expression(document)
            ):
                solver = z3.Solver()
                solver.add(query, z3.Not(document))
                assert solver.check() == z3.unsat


def test_inverted_index_and_incremental_solver() -> None:
    x = z3.Real("x")
    formulas = {"a": z3.And(x >= 0, x <= 1), "b": x <= 2, "c": x > 2}
    index = SymbolicIndex(formulas)
    assert index.proved("a", "b")
    assert index.rank("a", ["b", "c"])[0] == "b"
    verifier = IncrementalVerifier(formulas["a"], 1000)
    assert verifier.check(formulas["b"])[0] == "unsat"
    sat_result = verifier.check(formulas["c"])
    assert sat_result[0] == "sat"
    assert sat_result[3] > 0
    assert sat_result[4]
    assert verifier.check(formulas["b"]) == verifier.check(formulas["b"])


def test_complete_qrels_and_deadline_accounting() -> None:
    x = z3.Int("x")
    formulas = {"q": x > 0, "positive": x >= 0, "negative": x < 0}
    qrels = build_qrels(["q"], list(formulas), formulas, 1000)
    validate_qrels(qrels, ["q"], list(formulas))
    assert len(qrels) == 2
    assert qrels.set_index("doc_id").status.to_dict() == {
        "positive": "UNSAT",
        "negative": "SAT",
    }
    assert bool(qrels.set_index("doc_id").loc["negative", "has_counterexample"])
    trace = [(1, 4.0, 1), (2, 8.0, 1)]
    assert budget_prefix(trace, 2.0, 5.0) == (1, 1, 2, 8.0)
    assert budget_prefix([(1, 7.0, 1)], 6.0, 5.0) == (0, 0, 0, 6.0)
    duplicate = qrels.iloc[[0, 0]].copy()
    with pytest.raises(ValueError, match="exactly once"):
        validate_qrels(duplicate, ["q"], list(formulas))
    with pytest.raises(ValueError, match="conflicting sorts"):
        validate_type_mapping(
            {"q": {"x": "Int"}, "positive": {"x": "Real"}},
            ["q"],
            ["positive"],
        )
