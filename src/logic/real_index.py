"""GreenTrie-inspired postings and conservative linear implication proofs.

This is deliberately not a GreenTrie implementation: it has no L-Trie or
partial-order implication graph. Unsupported Boolean/arithmetic syntax only
receives a similarity score; it never receives an index proof.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import z3


def _constant(term: z3.ExprRef) -> Fraction | None:
    if z3.is_rational_value(term):
        return Fraction(term.numerator_as_long(), term.denominator_as_long())
    return None


def _affine(term: z3.ExprRef) -> tuple[dict[str, Fraction], Fraction]:
    number = _constant(term)
    if number is not None:
        return {}, number
    kind = term.decl().kind()
    if z3.is_const(term) and kind == z3.Z3_OP_UNINTERPRETED:
        return {f"{term}:{term.sort()}": Fraction(1)}, Fraction(0)
    children = term.children()
    if kind in (z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_UMINUS):
        factors = [1] * len(children)
        if kind == z3.Z3_OP_SUB:
            factors[1:] = [-1] * (len(children) - 1)
        if kind == z3.Z3_OP_UMINUS:
            factors = [-1]
        coeffs: dict[str, Fraction] = defaultdict(Fraction)
        constant = Fraction(0)
        for child, factor in zip(children, factors, strict=True):
            part, offset = _affine(child)
            for name, value in part.items():
                coeffs[name] += factor * value
            constant += factor * offset
        return dict(coeffs), constant
    if kind == z3.Z3_OP_MUL and len(children) == 2:
        left, right = children
        factor = _constant(left)
        other = right
        if factor is None:
            factor = _constant(right)
            other = left
        if factor is not None:
            coeffs, offset = _affine(other)
            return {
                name: factor * value for name, value in coeffs.items()
            }, factor * offset
    if kind == z3.Z3_OP_TO_REAL and len(children) == 1:
        return _affine(children[0])
    raise ValueError("not a supported linear term")


def _normal(left: z3.ExprRef, right: z3.ExprRef) -> tuple[tuple, Fraction]:
    a, ac = _affine(left)
    b, bc = _affine(right)
    coeffs = {name: a.get(name, 0) - b.get(name, 0) for name in a.keys() | b.keys()}
    coeffs = {name: value for name, value in coeffs.items() if value}
    if not coeffs:
        raise ValueError("constant comparison")
    scale = abs(next(value for _, value in sorted(coeffs.items())))
    key = tuple((name, value / scale) for name, value in sorted(coeffs.items()))
    return key, (bc - ac) / scale


def _linear_bound(atom: z3.ExprRef) -> list[tuple[tuple, Fraction, bool]]:
    kind = atom.decl().kind()
    left, right = atom.children()
    if kind == z3.Z3_OP_EQ:
        return [(*_normal(left, right), False), (*_normal(right, left), False)]
    if kind in (z3.Z3_OP_LE, z3.Z3_OP_LT):
        return [(*_normal(left, right), kind == z3.Z3_OP_LT)]
    if kind in (z3.Z3_OP_GE, z3.Z3_OP_GT):
        return [(*_normal(right, left), kind == z3.Z3_OP_GT)]
    raise ValueError("unsupported comparison")


def _flatten(expr: z3.ExprRef) -> list[z3.ExprRef]:
    if z3.is_and(expr):
        return [atom for child in expr.children() for atom in _flatten(child)]
    return [expr]


@dataclass(frozen=True)
class Signature:
    exact_atoms: frozenset[str]
    bounds: dict[tuple, tuple[Fraction, bool]] | None
    ast_counts: Counter[int]
    num_variables: int
    num_constraints: int


def compile_expression(expr: z3.ExprRef) -> Signature:
    atoms = _flatten(expr)
    bounds: dict[tuple, tuple[Fraction, bool]] = {}
    supported = True
    for atom in atoms:
        try:
            for key, value, strict in _linear_bound(atom):
                current = bounds.get(key)
                if (
                    current is None
                    or value < current[0]
                    or (value == current[0] and strict and not current[1])
                ):
                    bounds[key] = value, strict
        except (ValueError, TypeError):
            supported = False
    counts: Counter[int] = Counter()
    variables: set[str] = set()
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        kind = node.decl().kind()
        counts[kind] += 1
        if z3.is_const(node) and kind == z3.Z3_OP_UNINTERPRETED:
            variables.add(f"{node}:{node.sort()}")
        stack.extend(node.children())
    return Signature(
        frozenset(atom.sexpr() for atom in atoms),
        bounds if supported else None,
        counts,
        len(variables),
        len(atoms),
    )


def proves_implication(query: Signature, document: Signature) -> bool:
    if document.exact_atoms.issubset(query.exact_atoms):
        return True
    if query.bounds is None or document.bounds is None:
        return False
    for key, (target, strict) in document.bounds.items():
        source = query.bounds.get(key)
        if source is None or source[0] > target:
            return False
        if source[0] == target and strict and not source[1]:
            return False
    return True


def ast_similarity(left: Signature, right: Signature) -> float:
    intersection = sum((left.ast_counts & right.ast_counts).values())
    denominator = sum(left.ast_counts.values()) + sum(right.ast_counts.values())
    return 2 * intersection / denominator if denominator else 0.0


class SymbolicIndex:
    def __init__(self, formulas: dict[str, z3.ExprRef]):
        self.started = perf_counter()
        self.signatures = {
            name: compile_expression(expr) for name, expr in formulas.items()
        }
        self.exact_postings: dict[str, set[str]] = defaultdict(set)
        self.bound_postings: dict[tuple, set[str]] = defaultdict(set)
        for name, signature in self.signatures.items():
            for atom in signature.exact_atoms:
                self.exact_postings[atom].add(name)
            for normal in signature.bounds or {}:
                self.bound_postings[normal].add(name)
        self.proof_cache: dict[tuple[str, str], bool] = {}
        self.build_seconds = perf_counter() - self.started

    def proved(self, query_id: str, document_id: str) -> bool:
        key = query_id, document_id
        if key not in self.proof_cache:
            self.proof_cache[key] = proves_implication(
                self.signatures[query_id], self.signatures[document_id]
            )
        return self.proof_cache[key]

    def rank(self, query_id: str, document_ids: list[str]) -> list[str]:
        query = self.signatures[query_id]
        postings: Counter[str] = Counter()
        for atom in query.exact_atoms:
            postings.update(self.exact_postings.get(atom, ()))
        for normal in query.bounds or {}:
            postings.update(self.bound_postings.get(normal, ()))
        return sorted(
            document_ids,
            key=lambda name: (
                -int(self.proved(query_id, name)),
                -postings[name],
                -ast_similarity(query, self.signatures[name]),
                name,
            ),
        )


class IncrementalVerifier:
    """Reuse a query context, measure conversion and solver time separately."""

    def __init__(self, query: z3.ExprRef, timeout_ms: int):
        self.query = query
        self.solver = z3.Solver()
        self.solver.set("timeout", timeout_ms)
        self.solver.add(query)
        self.cache: dict[int, tuple[str, float, float, float, bool]] = {}

    def check(self, document: z3.ExprRef) -> tuple[str, float, float, float, bool]:
        key = document.get_id()
        if key in self.cache:
            return self.cache[key]
        start = perf_counter()
        negated = z3.Not(document)
        self.solver.push()
        self.solver.add(negated)
        conversion_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        status = str(self.solver.check())
        solve_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        has_counterexample = False
        if status == "sat":
            model = self.solver.model()
            has_counterexample = z3.is_true(
                model.eval(self.query, model_completion=True)
            ) and z3.is_false(model.eval(document, model_completion=True))
            if not has_counterexample:
                raise AssertionError("SAT model does not replay as a counterexample")
        model_ms = (perf_counter() - start) * 1000
        self.solver.pop()
        result = status, conversion_ms, solve_ms, model_ms, has_counterexample
        self.cache[key] = result
        return result
