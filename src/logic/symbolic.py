"""Conservative, solver-free conjunctive subsumption and AST overlap."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from .expressions import Formula


@dataclass
class SymbolicSignature:
    logic: str
    variables: tuple[str, ...]
    atoms: frozenset[str]
    bounds: dict[tuple[int, ...], tuple[Fraction, bool]] | None
    ast_counts: Counter[str]


def compile_formula(formula: Formula) -> SymbolicSignature:
    tree = ast.parse(formula.text, mode="eval")
    return SymbolicSignature(
        formula.logic,
        formula.variables,
        atoms(formula),
        normalized_bounds(formula),
        Counter(type(node).__name__ for node in ast.walk(tree)),
    )


def compiled_implies(a: SymbolicSignature, b: SymbolicSignature) -> bool:
    if (a.logic, a.variables) != (b.logic, b.variables):
        return False
    if a.bounds is None or b.bounds is None:
        return b.atoms.issubset(a.atoms)
    for key, (bound, strict) in b.bounds.items():
        candidate = a.bounds.get(key)
        if candidate is None or candidate[0] > bound:
            return False
        if candidate[0] == bound and strict and not candidate[1]:
            return False
    return True


def compiled_ast_similarity(a: SymbolicSignature, b: SymbolicSignature) -> float:
    overlap = sum((a.ast_counts & b.ast_counts).values())
    return 2 * overlap / (sum(a.ast_counts.values()) + sum(b.ast_counts.values()))


def atoms(formula: Formula) -> frozenset[str]:
    root = ast.parse(formula.text, mode="eval").body

    def flatten(node: ast.AST) -> list[ast.AST]:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return [atom for child in node.values for atom in flatten(child)]
        return [node]

    return frozenset(ast.dump(node, include_attributes=False) for node in flatten(root))


def subset_implies(a: Formula, b: Formula) -> bool:
    """Sound for pure conjunctions of identical atoms; returns only proved cases."""
    if (a.logic, a.variables) != (b.logic, b.variables):
        return False
    return atoms(b).issubset(atoms(a))


def normalized_bounds(
    formula: Formula,
) -> dict[tuple[int, ...], tuple[Fraction, bool]] | None:
    """Normalize individual linear half-spaces; None denotes unsupported syntax."""
    root = ast.parse(formula.text, mode="eval").body
    variables = formula.variables

    def affine(node: ast.AST) -> tuple[tuple[int, ...], int]:
        if isinstance(node, ast.Name) and node.id in variables:
            return tuple(int(name == node.id) for name in variables), 0
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return (0,) * len(variables), node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            coeff, const = affine(node.operand)
            scale = -1 if isinstance(node.op, ast.USub) else 1
            return tuple(scale * value for value in coeff), scale * const
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                left, lc = affine(node.left)
                right, rc = affine(node.right)
                scale = -1 if isinstance(node.op, ast.Sub) else 1
                return tuple(
                    a + scale * b for a, b in zip(left, right, strict=True)
                ), lc + scale * rc
            if isinstance(node.op, ast.Mult):
                left, lc = affine(node.left)
                right, rc = affine(node.right)
                if any(left) and any(right):
                    raise ValueError("nonlinear")
                if any(left):
                    return tuple(value * rc for value in left), lc * rc
                return tuple(value * lc for value in right), rc * lc
        raise ValueError("unsupported arithmetic")

    def flatten(node: ast.AST) -> list[ast.AST]:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return [atom for child in node.values for atom in flatten(child)]
        return [node]

    bounds: dict[tuple[int, ...], tuple[Fraction, bool]] = {}
    try:
        for node in flatten(root):
            if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                return None
            left, lc = affine(node.left)
            right, rc = affine(node.comparators[0])
            op = node.ops[0]
            directions = (
                (1, -1)
                if isinstance(op, ast.Eq)
                else ((-1,) if isinstance(op, (ast.Gt, ast.GtE)) else (1,))
            )
            if not isinstance(op, (ast.Eq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                return None
            strict = isinstance(op, (ast.Lt, ast.Gt))
            for direction in directions:
                coeff = tuple(
                    direction * (a - b) for a, b in zip(left, right, strict=True)
                )
                bound = direction * (rc - lc)
                if formula.logic == "QF_LIA" and strict:
                    bound -= 1
                    strict = False
                divisor = gcd(*coeff)
                if not divisor:
                    return None
                key = tuple(value // divisor for value in coeff)
                candidate = (Fraction(bound, divisor), strict)
                old = bounds.get(key)
                if (
                    old is None
                    or candidate[0] < old[0]
                    or (candidate[0] == old[0] and candidate[1] and not old[1])
                ):
                    bounds[key] = candidate
    except ValueError:
        return None
    return bounds


def bounds_implies(a: Formula, b: Formula) -> bool:
    """Sound but incomplete proof by matching normalized half-space normals."""
    return compiled_implies(compile_formula(a), compile_formula(b))


def ast_similarity(a: Formula, b: Formula) -> float:
    return compiled_ast_similarity(compile_formula(a), compile_formula(b))
