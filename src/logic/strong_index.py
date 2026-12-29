"""Bounded-DNF implication index with a GreenTrie-inspired exact-atom trie.

This is not GreenTrie: it has no implication DAG or general theory-aware trie.
Only sound subset/normalized-linear-bound deductions are treated as proofs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import z3

from src.logic.real_index import (
    Signature,
    ast_similarity,
    compile_expression,
    proves_implication,
)


def _number(term: z3.ExprRef) -> Fraction | None:
    if z3.is_int_value(term):
        return Fraction(term.as_long())
    if z3.is_rational_value(term):
        return Fraction(term.numerator_as_long(), term.denominator_as_long())
    return None


def _affine(term: z3.ExprRef) -> tuple[dict[str, Fraction], Fraction]:
    number = _number(term)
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
        offset = Fraction(0)
        for child, factor in zip(children, factors, strict=True):
            part, constant = _affine(child)
            for name, value in part.items():
                coeffs[name] += factor * value
            offset += factor * constant
        return dict(coeffs), offset
    if kind == z3.Z3_OP_MUL and len(children) == 2:
        left, right = children
        factor = _number(left)
        other = right
        if factor is None:
            factor = _number(right)
            other = left
        if factor is not None:
            coeffs, offset = _affine(other)
            return {
                name: factor * value for name, value in coeffs.items()
            }, factor * offset
    if kind == z3.Z3_OP_TO_REAL and len(children) == 1:
        return _affine(children[0])
    raise ValueError("unsupported linear term")


def _normal(left: z3.ExprRef, right: z3.ExprRef) -> tuple[tuple, Fraction]:
    a, ac = _affine(left)
    b, bc = _affine(right)
    coeffs = {
        name: a.get(name, 0) - b.get(name, 0)
        for name in a.keys() | b.keys()
        if a.get(name, 0) != b.get(name, 0)
    }
    if not coeffs:
        raise ValueError("constant comparison")
    scale = abs(next(value for _, value in sorted(coeffs.items())))
    return tuple((name, value / scale) for name, value in sorted(coeffs.items())), (
        bc - ac
    ) / scale


def _bounds_for_atom(atom: z3.ExprRef) -> list[tuple[tuple, Fraction, bool]]:
    kind = atom.decl().kind()
    if kind not in (z3.Z3_OP_EQ, z3.Z3_OP_LE, z3.Z3_OP_LT, z3.Z3_OP_GE, z3.Z3_OP_GT):
        raise ValueError("unsupported comparison")
    left, right = atom.children()
    if kind == z3.Z3_OP_EQ:
        return [(*_normal(left, right), False), (*_normal(right, left), False)]
    if kind in (z3.Z3_OP_LE, z3.Z3_OP_LT):
        return [(*_normal(left, right), kind == z3.Z3_OP_LT)]
    return [(*_normal(right, left), kind == z3.Z3_OP_GT)]


def _flatten(expr: z3.ExprRef) -> list[z3.ExprRef]:
    if z3.is_and(expr):
        return [atom for child in expr.children() for atom in _flatten(child)]
    return [expr]


def compile_linear_expression(expr: z3.ExprRef) -> Signature:
    base = compile_expression(expr)
    bounds: dict[tuple, tuple[Fraction, bool]] = {}
    for atom in _flatten(expr):
        try:
            for key, threshold, strict in _bounds_for_atom(atom):
                old = bounds.get(key)
                if (
                    old is None
                    or threshold < old[0]
                    or (threshold == old[0] and strict and not old[1])
                ):
                    bounds[key] = threshold, strict
        except (ValueError, TypeError):
            return Signature(
                base.exact_atoms,
                None,
                base.ast_counts,
                base.num_variables,
                base.num_constraints,
            )
    return Signature(
        base.exact_atoms,
        bounds,
        base.ast_counts,
        base.num_variables,
        base.num_constraints,
    )


def dnf_clauses(
    expr: z3.ExprRef, limit: int = 32
) -> list[tuple[z3.ExprRef, ...]] | None:
    """Expand syntactic And/Or only; return None if expansion would exceed limit."""
    if limit < 1:
        raise ValueError("DNF limit must be positive")
    if z3.is_or(expr):
        result = []
        for child in expr.children():
            clauses = dnf_clauses(child, limit)
            if clauses is None or len(result) + len(clauses) > limit:
                return None
            result.extend(clauses)
        return result
    if z3.is_and(expr):
        result: list[tuple[z3.ExprRef, ...]] = [()]
        for child in expr.children():
            clauses = dnf_clauses(child, limit)
            if clauses is None or len(result) * len(clauses) > limit:
                return None
            result = [left + right for left in result for right in clauses]
        return result
    return [(expr,)]


def _signature_for_clause(clause: tuple[z3.ExprRef, ...]) -> Signature:
    return compile_linear_expression(z3.And(*clause))


@dataclass(frozen=True)
class IndexedFormula:
    whole: Signature
    branches: tuple[Signature, ...] | None


class ExactAtomTrie:
    """Trie over sorted exact atoms; enumerate document conjunctions in a query."""

    def __init__(self) -> None:
        self.root: dict = {}
        self.nodes = 1

    def add(self, atoms: frozenset[str], document_id: str) -> None:
        node = self.root
        for atom in sorted(atoms):
            if atom not in node:
                node[atom] = {}
                self.nodes += 1
            node = node[atom]
        node.setdefault(None, set()).add(document_id)

    def subsets(self, query_atoms: frozenset[str]) -> set[str]:
        found: set[str] = set()
        stack = [self.root]
        while stack:
            node = stack.pop()
            found.update(node.get(None, ()))
            for atom, child in node.items():
                if atom is not None and atom in query_atoms:
                    stack.append(child)
        return found


class EnhancedSymbolicIndex:
    def __init__(
        self,
        formulas: dict[str, z3.ExprRef],
        *,
        dnf_limit: int = 32,
        use_dnf: bool = True,
        use_trie: bool = True,
        use_bounds: bool = True,
    ) -> None:
        start = perf_counter()
        self.use_dnf = use_dnf
        self.use_trie = use_trie
        self.use_bounds = use_bounds
        self.formulas: dict[str, IndexedFormula] = {}
        self.trie = ExactAtomTrie()
        self.atom_postings: dict[str, set[str]] = defaultdict(set)
        self.bound_postings: dict[tuple, set[str]] = defaultdict(set)
        for document_id, expr in formulas.items():
            whole = compile_linear_expression(expr)
            clauses = dnf_clauses(expr, dnf_limit) if use_dnf else None
            branches = (
                tuple(_signature_for_clause(clause) for clause in clauses)
                if clauses is not None
                else None
            )
            self.formulas[document_id] = IndexedFormula(whole, branches)
            for branch in branches or (whole,):
                if use_trie:
                    self.trie.add(branch.exact_atoms, document_id)
                for atom in branch.exact_atoms:
                    self.atom_postings[atom].add(document_id)
                for normal in branch.bounds or {}:
                    self.bound_postings[normal].add(document_id)
        self.proof_cache: dict[tuple[str, str], bool] = {}
        self.build_seconds = perf_counter() - start

    def _branch_proof(self, query: Signature, document: Signature) -> bool:
        if self.use_bounds:
            return proves_implication(query, document)
        return document.exact_atoms.issubset(query.exact_atoms)

    def proved(self, query_id: str, document_id: str) -> bool:
        key = query_id, document_id
        if key not in self.proof_cache:
            query = self.formulas[query_id]
            document = self.formulas[document_id]
            if query.branches is not None and document.branches is not None:
                proof = all(
                    any(self._branch_proof(q, d) for d in document.branches)
                    for q in query.branches
                )
            else:
                proof = self._branch_proof(query.whole, document.whole)
            self.proof_cache[key] = proof
        return self.proof_cache[key]

    def rank(self, query_id: str, document_ids: list[str]) -> list[str]:
        query = self.formulas[query_id]
        branches = query.branches or (query.whole,)
        postings: Counter[str] = Counter()
        trie_hits: Counter[str] = Counter()
        for branch in branches:
            for atom in branch.exact_atoms:
                postings.update(self.atom_postings.get(atom, ()))
            for normal in branch.bounds or {}:
                postings.update(self.bound_postings.get(normal, ()))
            if self.use_trie:
                trie_hits.update(self.trie.subsets(branch.exact_atoms))
        return sorted(
            document_ids,
            key=lambda name: (
                -int(self.proved(query_id, name)),
                -trie_hits[name],
                -postings[name],
                -ast_similarity(query.whole, self.formulas[name].whole),
                name,
            ),
        )
