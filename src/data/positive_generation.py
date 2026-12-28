"""Deterministic bivariate algebra groups, seeded only from MathNet train IDs.

No Olympiad statement is rewritten or assumed equivalent to a generated task.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import sympy as sp

from src.features.equivalence import canonical_signature
from src.preprocessing.math_parser import parse_problem

X, Y, U, V = sp.symbols("x y u v", real=True)
TRAIN_TEMPLATES = (
    "square_sum",
    "square_difference",
    "difference_squares",
    "binomial_product",
    "distributed_linear",
    "common_factor",
    "shifted_square",
    "bilinear_product",
)
HOLDOUT_TEMPLATES = ("difference_of_binomial_squares", "mixed_quadratic_shift")
GENERATOR_VERSION = "controlled_bivariate_v1"


@dataclass(frozen=True)
class GeneratedGroup:
    group_id: str
    source_task_id: str
    source_group_id: str
    template_family: str
    query: str
    positive: str
    hard_1: str
    hard_2: str
    query_signature: str
    split: str


def _id(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _expression(kind: str, a: int, b: int, c: int, d: int):
    if kind == "square_sum":
        return (X + a * Y) ** 2
    if kind == "square_difference":
        return (a * X - Y) ** 2
    if kind == "difference_squares":
        return (a * X + b * Y) * (a * X - b * Y)
    if kind == "binomial_product":
        return (X + a * Y) * (X + b * Y)
    if kind == "distributed_linear":
        return a * (X + b * Y) + c * (X + d * Y)
    if kind == "common_factor":
        return a * X + a * b * Y
    if kind == "shifted_square":
        return (X + a * Y) ** 2 + b * X + c * Y
    if kind == "bilinear_product":
        return (a * X + b * Y) * (c * X + d * Y)
    if kind == "difference_of_binomial_squares":
        return (X + a * Y) ** 2 - (X - b * Y) ** 2
    if kind == "mixed_quadratic_shift":
        return (a * X - b * Y) * (X + c * Y) + d * X
    raise ValueError(kind)


def _text(expr: sp.Expr, variables=(X, Y), wording: int = 0) -> str:
    if variables != (X, Y):
        expr = expr.xreplace({X: variables[0], Y: variables[1]})
    latex = sp.latex(expr)
    templates = (
        "Simplify ${}$.",
        "Rewrite ${}$ in an equivalent simplified form.",
        "Give a simplified expression equivalent to ${}$.",
    )
    return templates[wording % len(templates)].format(latex)


def make_group(
    source_task_id: str,
    source_group_id: str,
    kind: str,
    seed: int,
    split: str = "train",
    nonce: int = 0,
) -> GeneratedGroup:
    rng = random.Random(int(_id(seed, source_task_id, kind, nonce), 16))
    a = rng.randint(2, 2000)
    b, c, d = [rng.randint(2, 35) for _ in range(3)]
    if a == b:
        b += 1
    expression = _expression(kind, a, b, c, d)
    expanded = sp.expand(expression)
    # Both orientations occur in positives; hard negatives have both forms too.
    query_expr, positive_expr = (
        (expression, expanded) if rng.randrange(2) else (expanded, expression)
    )
    hard_1 = _expression(kind, a + 1, b, c, d)
    hard_2_by_kind = {
        "square_sum": X + a * Y,  # squared expression becomes linear
        "square_difference": (a * X + Y) ** 2,  # inner sign changes
        "difference_squares": (a * X + b * Y) ** 2,  # minus becomes plus
        "binomial_product": (X + a * Y) + (X + b * Y),  # product becomes sum
        "distributed_linear": a * (X + b * Y) - c * (X + d * Y),
        "common_factor": a * X - a * b * Y,
        "shifted_square": (X + a * Y) ** 2 + b * X - c * Y,
        "bilinear_product": (a * X + b * Y) * (c * X - d * Y),
    }
    hard_2 = hard_2_by_kind.get(kind, sp.expand(expression) + X * Y)
    query = _text(query_expr, wording=rng.randrange(3))
    positive = _text(positive_expr, (U, V), wording=rng.randrange(3))
    first = _text(hard_1, (U, V) if rng.randrange(2) else (X, Y), rng.randrange(3))
    second = _text(hard_2, (U, V) if rng.randrange(2) else (X, Y), rng.randrange(3))
    parsed = [parse_problem(item) for item in (query, positive, first, second)]
    signatures = [canonical_signature(item) for item in parsed]
    if any(item is None for item in signatures):
        raise ValueError(f"Unsupported generated group: {kind}")
    if signatures[0] != signatures[1] or signatures[0] in signatures[2:]:
        raise ValueError(f"Invalid group labels: {kind}")
    return GeneratedGroup(
        _id("group", source_task_id, kind, nonce),
        source_task_id,
        source_group_id,
        kind,
        query,
        positive,
        first,
        second,
        signatures[0],
        split,
    )


def generate_groups(
    train_sources: list[dict], count: int, holdout_count: int, seed: int
) -> tuple[list[GeneratedGroup], list[GeneratedGroup]]:
    ordered = []
    seen_source_groups = set()
    for row in sorted(train_sources, key=lambda item: _id(seed, item["id"])):
        if row["group_id"] not in seen_source_groups:
            ordered.append(row)
            seen_source_groups.add(row["group_id"])
    if len(ordered) < count + holdout_count:
        raise ValueError("Not enough distinct MathNet training source IDs")
    groups, holdout = [], []
    seen_signatures = set()
    for selected, kinds, output, split in [
        (ordered[:count], TRAIN_TEMPLATES, groups, "train"),
        (ordered[count : count + holdout_count], HOLDOUT_TEMPLATES, holdout, "holdout"),
    ]:
        for i, row in enumerate(selected):
            for nonce in range(100):
                candidate = make_group(
                    row["id"],
                    row["group_id"],
                    kinds[i % len(kinds)],
                    seed,
                    split,
                    nonce,
                )
                if candidate.query_signature not in seen_signatures:
                    break
            else:
                raise ValueError("Could not generate unique semantic group")
            seen_signatures.add(candidate.query_signature)
            output.append(candidate)
    if set(x.source_task_id for x in groups) & set(x.source_task_id for x in holdout):
        raise ValueError("Train/holdout source overlap")
    return groups, holdout
