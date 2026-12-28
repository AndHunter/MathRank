"""Stage 5 parser, equivalence, structure and retrieval invariants."""

from pathlib import Path

import pytest
import sympy as sp
from sympy.polys.polyerrors import NotInvertible

from src.features.equivalence import Verdict, canonical_signature, check_equivalence
from src.features.math_ast import extract_ast
from src.features.robustness import ROBUSTNESS_CASES
from src.features.symbolic import pair_features
from src.preprocessing.math_parser import ParseLimits, parse_formula, parse_problem
from src.retrieval.base import Document
from src.retrieval.symbolic import AstSimilarityRetriever, SymbolicRetriever


@pytest.mark.parametrize(
    "expression",
    ["1/2+x^2", r"\frac{x+1}{x-2}", r"x\le 3", r"|x-5|\le 2", r"\sin^2 x+\cos^2 x"],
)
def test_supported_formula(expression):
    result = parse_formula(expression)
    assert result.status == "parsed", result.reason
    assert result.raw == expression


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        r"\input{file}",
        "x^999",
        "9" * 100,
        "(" * 30 + "x" + ")" * 30,
    ],
)
def test_unsupported_is_safe(expression):
    assert parse_formula(expression).status == "unsupported"


def test_resource_limits():
    assert parse_formula("x+1", ParseLimits(max_chars=2)).reason == "character_limit"
    assert parse_formula("x+x+x", ParseLimits(max_tokens=4)).reason == "token_limit"
    assert canonical_signature(parse_problem("$(((x^8)^8)^8)$")) is None


@pytest.mark.parametrize("kind,left,right,expected,reason", ROBUSTNESS_CASES)
def test_controlled_transformation(kind, left, right, expected, reason):
    assert (
        check_equivalence(parse_problem(left), parse_problem(right)).verdict == expected
    ), kind


def test_domain_cannot_be_cancelled_away():
    restricted = parse_problem(r"$\frac{x^2-1}{x-1}$")
    unrestricted = parse_problem("$x+1$")
    same_domain = parse_problem(r"$x+1$ for $x\ne 1$")
    assert check_equivalence(restricted, unrestricted).verdict == Verdict.NON_EQUIVALENT
    assert check_equivalence(restricted, same_domain).verdict == Verdict.EQUIVALENT


def test_unknown_is_not_negative():
    result = check_equivalence(
        parse_problem(r"$\sum_{i=1}^{n}i$"), parse_problem("$n(n+1)/2$")
    )
    assert result.verdict == Verdict.UNKNOWN


def test_unsolved_symbolic_system_is_unknown_not_crash(monkeypatch):
    problem = parse_problem("$x+y=1$ $x-y=0$")
    assert canonical_signature(problem) is not None

    def failed_solver(*_args, **_kwargs):
        raise NotInvertible("zero divisor")

    monkeypatch.setattr(sp, "linsolve", failed_solver)
    assert canonical_signature(problem) is None


def test_ast_preserves_relations_and_constants():
    a = parse_problem(r"$x\le 3$")
    b = parse_problem(r"$z<3$")
    c = parse_problem(r"$z\le 4$")
    aa, bb, cc = (extract_ast(x) for x in (a, b, c))
    assert aa.relation_type == "<=" and bb.relation_type == "<"
    assert aa.variable_count == 1 and aa.node_count > 0
    assert aa.subtrees != bb.subtrees and aa.subtrees != cc.subtrees
    features = pair_features(a, b, aa, bb)
    assert not features.relation_match
    assert features.equivalence == Verdict.NON_EQUIVALENT


def test_symbolic_search_and_roundtrip(tmp_path: Path):
    docs = [
        Document("positive", "$z^2+7z+12$"),
        Document("hard", "$(x+3)(x+5)$"),
        Document("random", "$x=100$"),
    ]
    model = SymbolicRetriever(candidate_limit=2).fit(docs)
    hits = model.search("$(x+3)(x+4)$", 3)
    assert len(hits) == 3 and hits[0].doc_id == "positive"
    path = tmp_path / "symbolic.joblib"
    model.save(path)
    assert SymbolicRetriever.load(path).search("$(x+3)(x+4)$", 3) == hits
    ast = AstSimilarityRetriever(candidate_limit=2).fit(docs)
    assert len(ast.search("$(x+3)(x+4)$", 3)) == 3


def test_normalized_names_keep_variable_relationships():
    assert canonical_signature(parse_problem("$x+x$")) == canonical_signature(
        parse_problem("$z+z$")
    )
    assert canonical_signature(parse_problem("$x+x$")) != canonical_signature(
        parse_problem("$x+y$")
    )
