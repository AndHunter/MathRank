"""Stage 15 split, proof, and complete-label invariants."""

from __future__ import annotations

import io
import tarfile

import pandas as pd
import pytest
import z3
import zstandard

from scripts.label_logic_multisource import (
    namespace,
    validate_complete,
    validate_family_sorts,
)
from scripts.prepare_logic_multisource import scan_archive
from src.logic.real_data import ast_size
from src.logic.real_index import compile_expression
from src.logic.strong_index import (
    EnhancedSymbolicIndex,
    ExactAtomTrie,
    compile_linear_expression,
    dnf_clauses,
)


def test_namespace_prevents_unrelated_name_collisions() -> None:
    x = z3.Int("x")
    left = namespace(x > 0, "source-A")
    right = namespace(x > 0, "source-B")
    solver = z3.Solver()
    solver.add(left, z3.Not(right))
    assert solver.check() == z3.sat


def test_bounded_dnf_proof_is_sound() -> None:
    x = z3.Int("x")
    formulas = {
        "query": z3.Or(z3.And(x > 2, x < 5), z3.And(x > 10, x < 15)),
        "positive": z3.Or(x > 1, x > 9),
        "negative": x < 10,
    }
    index = EnhancedSymbolicIndex(formulas)
    assert index.proved("query", "positive")
    assert not index.proved("query", "negative")
    assert index.rank("query", ["negative", "positive"])[0] == "positive"
    for query_id in formulas:
        for document_id in formulas:
            if index.proved(query_id, document_id):
                solver = z3.Solver()
                solver.add(formulas[query_id], z3.Not(formulas[document_id]))
                assert solver.check() == z3.unsat
    assert dnf_clauses(formulas["query"], limit=1) is None


def test_integer_linear_bounds_and_unsupported_formula() -> None:
    x, y = z3.Ints("x y")
    examples = [
        x <= 2,
        2 * x <= 4,
        x < 3,
        x >= 0,
        x == 2,
        x + y <= 5,
        2 * x + 2 * y <= 10,
        z3.And(x > 0, x < 5),
    ]
    assert compile_linear_expression(x <= 2).bounds is not None
    assert compile_linear_expression(x * y <= 2).bounds is None
    assert ast_size(z3.And(*examples)) == sum(
        compile_expression(z3.And(*examples)).ast_counts.values()
    )
    index = EnhancedSymbolicIndex({str(i): expr for i, expr in enumerate(examples)})
    assert index.proved("1", "0")
    for query_id, query in enumerate(examples):
        for document_id, document in enumerate(examples):
            if index.proved(str(query_id), str(document_id)):
                solver = z3.Solver()
                solver.add(query, z3.Not(document))
                assert solver.check() == z3.unsat


def test_trie_subset_and_complete_labels() -> None:
    trie = ExactAtomTrie()
    trie.add(frozenset({"a", "b"}), "ab")
    trie.add(frozenset({"c"}), "c")
    assert trie.subsets(frozenset({"a", "b", "x"})) == {"ab"}
    qrels = pd.DataFrame(
        [
            {
                "query_id": "a",
                "doc_id": "b",
                "status": "SAT",
                "has_counterexample": True,
            },
            {
                "query_id": "b",
                "doc_id": "a",
                "status": "UNSAT",
                "has_counterexample": False,
            },
        ]
    )
    validate_complete(qrels, ["a", "b"])
    with pytest.raises(ValueError, match="exactly one"):
        validate_complete(qrels.iloc[[0, 0]], ["a", "b"])
    qrels.loc[0, "has_counterexample"] = False
    with pytest.raises(ValueError, match="counterexample"):
        validate_complete(qrels, ["a", "b"])


def test_source_audit_requires_file_level_licence(tmp_path) -> None:
    body = b"""(set-logic QF_LIA)
(set-info :license "https://creativecommons.org/licenses/by/4.0/")
(set-info :status sat)
(declare-const x Int)
(assert (> x 0))
(check-sat)
"""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for suffix, content in (
            ("good", body),
            ("unlicensed", body.replace(b":license", b":other")),
        ):
            path = f"non-incremental/QF_LIA/generator/family/{suffix}.smt2"
            info = tarfile.TarInfo(path)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    path = tmp_path / "sample.tar.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(raw.getvalue()))
    records, audit = scan_archive(path, 1000, {"generator"})
    assert len(records) == 1
    assert records[0]["source_path"].endswith("good.smt2")
    assert audit["generator"]["no_file_licence"] == 1


def test_source_model_rejects_conflicting_sorts() -> None:
    frame = pd.DataFrame(
        [
            {"family_id": "same", "variable_signature": "(('x', 'Int'),)"},
            {"family_id": "same", "variable_signature": "(('x', 'Real'),)"},
        ]
    )
    with pytest.raises(ValueError, match="Conflicting variable sorts"):
        validate_family_sorts(frame)
