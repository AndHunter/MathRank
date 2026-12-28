"""Conservative, bounded equivalence for controlled real algebra problems."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import sympy as sp
from sympy.core.relational import Relational
from sympy.polys.polyerrors import NotInvertible

from src.preprocessing.math_parser import ParsedProblem

from .math_ast import normalized


class Verdict(str, Enum):
    EQUIVALENT = "Equivalent"
    NON_EQUIVALENT = "Non-equivalent"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class EquivalenceResult:
    verdict: Verdict
    reason: str


def _parts(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _parts(item)
    else:
        yield value


def _excluded(main, constraints, symbol):
    bases = []
    for item in _parts((main,) + constraints):
        for node in sp.preorder_traversal(item):
            if isinstance(node, sp.Pow) and node.exp.is_negative:
                bases.append(node.base)
    for relation in constraints:
        if not isinstance(relation, sp.Unequality):
            return None
        bases.append(relation.lhs - relation.rhs)
    roots = set()
    for base in bases:
        try:
            if sp.count_ops(base) > 40 or _degree_bound(base) > 8:
                return None
            polynomial = sp.Poly(base, symbol)
            if polynomial.degree() > 2 or polynomial.total_degree() > 2:
                return None
            solution = sp.solveset(polynomial.as_expr(), symbol, domain=sp.S.Reals)
            if not isinstance(solution, sp.FiniteSet):
                return None
            roots.update(solution)
        except (sp.PolynomialError, ValueError, TypeError, NotImplementedError):
            return None
    return sp.FiniteSet(*roots)


def _safe_polynomial(expression, symbols):
    if sp.count_ops(expression) > 80 or _degree_bound(expression) > 8:
        return False
    if expression.has(sp.Abs, sp.sin, sp.cos) or any(
        isinstance(node, sp.Pow) and node.exp.is_Rational and node.exp.q != 1
        for node in sp.preorder_traversal(expression)
    ):
        return False
    try:
        polynomial = sp.Poly(expression, *symbols) if symbols else None
        return (
            polynomial is not None
            and polynomial.total_degree() <= 2
            and len(polynomial.terms()) <= 12
        )
    except (sp.PolynomialError, ValueError, TypeError):
        return False


def _degree_bound(node) -> int:
    """Cheap upper bound before any expanding polynomial operation."""
    if isinstance(node, sp.Symbol):
        return 1
    if isinstance(node, sp.Number):
        return 0
    if isinstance(node, sp.Pow):
        if not node.exp.is_Integer or abs(int(node.exp)) > 8:
            return 100
        return min(100, abs(int(node.exp)) * _degree_bound(node.base))
    if isinstance(node, sp.Add):
        return max((_degree_bound(item) for item in node.args), default=0)
    if isinstance(node, sp.Mul):
        return min(100, sum(_degree_bound(item) for item in node.args))
    return 100


def canonical_signature(problem: ParsedProblem) -> str | None:
    """Return a signature only when the supported class has an exact canonical form."""
    if problem.status != "parsed" or problem.main is None:
        return None
    main, constraints = normalized(problem)
    values = tuple(_parts((main,) + constraints))
    symbols = sorted(set().union(*(x.free_symbols for x in values)), key=str)
    if (
        len(symbols) > 2
        or sum(1 for x in values for _ in sp.preorder_traversal(x)) > 180
    ):
        return None
    try:
        if isinstance(main, tuple) and all(isinstance(x, sp.Equality) for x in main):
            if len(main) != 2 or len(symbols) != 2:
                return None
            equations = [x.lhs - x.rhs for x in main]
            if not all(
                _safe_polynomial(x, symbols)
                and sp.Poly(x, *symbols).total_degree() <= 1
                for x in equations
            ):
                return None
            domain = (
                _excluded(main, constraints, symbols[0]) if constraints else sp.EmptySet
            )
            if domain is None or domain != sp.EmptySet:
                return None
            solution = sp.linsolve(equations, symbols)
            return (
                "system:" + sp.srepr(solution)
                if isinstance(solution, sp.FiniteSet)
                else None
            )
        if isinstance(main, tuple) and len(symbols) != 1:
            return None
        if not symbols:
            if isinstance(main, Relational):
                return None
            if main.has(sp.sin, sp.cos):
                if sp.count_ops(main) > 24:
                    return None
                main = sp.trigsimp(main)
            return (
                "expression:"
                + sp.srepr(sp.cancel(main))
                + ":domain:"
                + sp.srepr(sp.S.Reals)
            )
        if len(symbols) != 1:
            if isinstance(main, Relational) or constraints:
                return None
            if not _safe_polynomial(main, symbols):
                return None
            return (
                "expression:"
                + sp.srepr(sp.expand(main))
                + ":domain:"
                + sp.srepr(sp.S.Reals)
            )
        symbol = symbols[0]
        excluded = _excluded(main, constraints, symbol)
        if excluded is None:
            return None
        domain = sp.S.Reals - excluded
        if isinstance(main, tuple):
            if not all(isinstance(x, Relational) for x in main):
                return None
            solution = sp.S.Reals
            for relation in main:
                part = _relation_solution(relation, symbol)
                if part is None:
                    return None
                solution = solution.intersect(part)
            return "solution:" + sp.srepr(solution.intersect(domain))
        if isinstance(main, Relational):
            solution = _relation_solution(main, symbol)
            return (
                "solution:" + sp.srepr(solution.intersect(domain))
                if solution is not None
                else None
            )
        if main.has(sp.Abs) or any(
            isinstance(node, sp.Pow) and node.exp.is_Rational and node.exp.q != 1
            for node in sp.preorder_traversal(main)
        ):
            return None
        if main.has(sp.sin, sp.cos):
            if sp.count_ops(main) > 24:
                return None
            main = sp.trigsimp(main)
            if main.has(sp.sin, sp.cos):
                return None
        if sp.count_ops(main) > 80 or _degree_bound(main) > 8:
            return None
        numerator, denominator = sp.fraction(sp.together(main))
        if not (
            _safe_polynomial(numerator, [symbol])
            and _safe_polynomial(denominator, [symbol])
        ):
            return None
        reduced = sp.cancel(main)
        return "expression:" + sp.srepr(reduced) + ":domain:" + sp.srepr(domain)
    except (
        ValueError,
        TypeError,
        NotImplementedError,
        RecursionError,
        ZeroDivisionError,
        sp.PolynomialError,
        NotInvertible,
    ):
        return None


def _relation_solution(relation: Relational, symbol: sp.Symbol):
    expression = relation.lhs - relation.rhs
    if isinstance(relation, sp.Equality):
        if not _safe_polynomial(expression, [symbol]):
            return None
        solution = sp.solveset(expression, symbol, domain=sp.S.Reals)
    elif isinstance(relation, sp.Unequality):
        return None
    else:
        if sp.count_ops(expression) > 40:
            return None
        if not (expression.has(sp.Abs) or _safe_polynomial(expression, [symbol])):
            return None
        solution = sp.solve_univariate_inequality(relation, symbol, relational=False)
    if isinstance(solution, (sp.ConditionSet, sp.ImageSet)):
        return None
    return solution


def check_equivalence(left: ParsedProblem, right: ParsedProblem) -> EquivalenceResult:
    a = canonical_signature(left)
    b = canonical_signature(right)
    if a is None or b is None:
        return EquivalenceResult(Verdict.UNKNOWN, "unsupported_or_unproved_class")
    if a.split(":", 1)[0] != b.split(":", 1)[0]:
        return EquivalenceResult(Verdict.UNKNOWN, "different_problem_semantics")
    return EquivalenceResult(
        Verdict.EQUIVALENT if a == b else Verdict.NON_EQUIVALENT,
        "exact_canonical_form_with_domain",
    )
