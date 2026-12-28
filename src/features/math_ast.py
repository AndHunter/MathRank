"""Structural summaries of parser-produced SymPy trees."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import sympy as sp
from sympy.core.relational import Relational

from src.preprocessing.math_parser import ParsedProblem


def normalized(problem: ParsedProblem) -> tuple[object, tuple[Relational, ...]]:
    values = (problem.main,) + problem.constraints
    symbols = sorted(
        set().union(*(getattr(x, "free_symbols", set()) for x in _flatten(values))),
        key=str,
    )
    mapping = {
        symbol: sp.Symbol(f"v{i}", real=True) for i, symbol in enumerate(symbols)
    }

    def replace(item):
        return (
            tuple(replace(x) for x in item)
            if isinstance(item, tuple)
            else item.xreplace(mapping)
        )

    return replace(problem.main), tuple(replace(x) for x in problem.constraints)


def _flatten(items):
    for item in items:
        if isinstance(item, tuple):
            yield from _flatten(item)
        elif item is not None:
            yield item


def _label(node: object, normalize_variables: bool) -> str:
    if isinstance(node, sp.Symbol):
        return "VAR" if normalize_variables else f"VAR:{node}"
    if isinstance(node, sp.Number):
        return f"NUM:{node}"
    if isinstance(node, Relational):
        return f"REL:{node.rel_op}"
    return type(node).__name__


@dataclass(frozen=True)
class AstFeatures:
    status: str
    operators: dict[str, int]
    subtrees: dict[str, int]
    paths: dict[str, int]
    raw_subtrees: dict[str, int]
    depth: int
    node_count: int
    variable_count: int
    degree: int | None
    monomial_count: int | None
    has_fraction: bool
    has_power: bool
    relation_type: str


def extract_ast(problem: ParsedProblem, max_nodes: int = 256) -> AstFeatures:
    if problem.status != "parsed" or problem.main is None:
        return AstFeatures(
            "unsupported", {}, {}, {}, {}, 0, 0, 0, None, None, False, False, "none"
        )
    main, constraints = normalized(problem)
    ops, subtrees, paths, raw_subtrees = Counter(), Counter(), Counter(), Counter()
    nodes = 0
    maximum_depth = 0
    has_fraction = False
    has_power = False

    def visit(
        node, depth: int, parents: tuple[str, ...], normalize_variables: bool
    ) -> str:
        nonlocal nodes, maximum_depth, has_fraction, has_power
        if isinstance(node, tuple):
            child = [
                visit(x, depth + 1, parents + ("SYSTEM",), normalize_variables)
                for x in node
            ]
            result = "SYSTEM(" + ",".join(child) + ")"
            (subtrees if normalize_variables else raw_subtrees)[result] += 1
            return result
        nodes += int(normalize_variables)
        if nodes > max_nodes:
            raise ValueError("ast_node_limit")
        maximum_depth = (
            max(maximum_depth, depth) if normalize_variables else maximum_depth
        )
        label = _label(node, normalize_variables)
        if normalize_variables:
            if not isinstance(node, (sp.Symbol, sp.Number)):
                ops[label] += 1
            paths["/".join((parents + (label,))[-3:])] += 1
            if isinstance(node, sp.Pow):
                has_power = True
                has_fraction |= bool(node.exp.is_negative)
        children = [
            visit(x, depth + 1, parents + (label,), normalize_variables)
            for x in node.args
        ]
        if isinstance(node, (sp.Add, sp.Mul)):
            children.sort()
        result = label + ("(" + ",".join(children) + ")" if children else "")
        (subtrees if normalize_variables else raw_subtrees)[result] += 1
        return result

    try:
        visit((main,) + constraints, 0, (), True)
        visit((problem.main,) + problem.constraints, 0, (), False)
    except ValueError:
        return AstFeatures(
            "unsupported", {}, {}, {}, {}, 0, 0, 0, None, None, False, False, "none"
        )
    symbols = set().union(
        *(getattr(x, "free_symbols", set()) for x in _flatten((main,) + constraints))
    )
    expression = main.lhs - main.rhs if isinstance(main, sp.Equality) else main
    degree = monomials = None
    if isinstance(expression, sp.Expr) and not expression.has(sp.sin, sp.cos, sp.Abs):
        try:
            polynomial = (
                sp.Poly(expression, *sorted(symbols, key=str)) if symbols else None
            )
            if polynomial is not None and polynomial.total_degree() <= 8:
                degree, monomials = (
                    int(polynomial.total_degree()),
                    len(polynomial.terms()),
                )
        except (sp.PolynomialError, ValueError, TypeError):
            pass
    relation = (
        "system"
        if isinstance(main, tuple)
        else main.rel_op
        if isinstance(main, Relational)
        else "expression"
    )
    return AstFeatures(
        "parsed",
        dict(ops),
        dict(subtrees),
        dict(paths),
        dict(raw_subtrees),
        maximum_depth,
        nodes,
        len(symbols),
        degree,
        monomials,
        has_fraction,
        has_power,
        relation,
    )
