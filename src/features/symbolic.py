"""Interpretable pairwise structural similarities, without benchmark metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.preprocessing.math_parser import ParsedProblem

from .equivalence import Verdict, canonical_signature
from .math_ast import AstFeatures


def _jaccard(a: dict, b: dict) -> float:
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left or right else 0.0


def _cosine(a: dict, b: dict) -> float:
    dot = sum(value * b.get(key, 0) for key, value in a.items())
    na = math.sqrt(sum(x * x for x in a.values()))
    nb = math.sqrt(sum(x * x for x in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass(frozen=True)
class PairFeatures:
    canonical_match: bool
    operator_similarity: float
    subtree_jaccard: float
    path_jaccard: float
    depth_difference: int
    degree_difference: int | None
    relation_match: bool
    normalized_similarity: float
    raw_similarity: float
    equivalence: Verdict


def pair_features(
    left: ParsedProblem,
    right: ParsedProblem,
    a: AstFeatures,
    b: AstFeatures,
    left_signature: str | None = None,
    right_signature: str | None = None,
    compute_equivalence: bool = True,
    signatures_precomputed: bool = False,
) -> PairFeatures:
    if compute_equivalence and not signatures_precomputed:
        left_signature = (
            left_signature if left_signature is not None else canonical_signature(left)
        )
        right_signature = (
            right_signature
            if right_signature is not None
            else canonical_signature(right)
        )
    verdict = (
        Verdict.EQUIVALENT
        if left_signature == right_signature
        else Verdict.NON_EQUIVALENT
    )
    if (
        not left_signature
        or not right_signature
        or left_signature.split(":", 1)[0] != right_signature.split(":", 1)[0]
    ):
        verdict = Verdict.UNKNOWN
    return PairFeatures(
        bool(left_signature and left_signature == right_signature),
        _cosine(a.operators, b.operators),
        _jaccard(a.subtrees, b.subtrees),
        _jaccard(a.paths, b.paths),
        abs(a.depth - b.depth),
        abs(a.degree - b.degree)
        if a.degree is not None and b.degree is not None
        else None,
        a.relation_type == b.relation_type,
        _jaccard(a.subtrees, b.subtrees),
        _jaccard(a.raw_subtrees, b.raw_subtrees),
        verdict,
    )


def ast_score(features: PairFeatures) -> float:
    return (
        0.25 * features.operator_similarity
        + 0.30 * features.subtree_jaccard
        + 0.20 * features.path_jaccard
        + 0.15 * features.normalized_similarity
        + 0.10 * float(features.relation_match)
        - 0.01 * min(features.depth_difference, 10)
    )


def symbolic_score(features: PairFeatures) -> float:
    base = ast_score(features)
    return base + (
        3.0
        if features.equivalence == Verdict.EQUIVALENT
        else -0.5
        if features.equivalence == Verdict.NON_EQUIVALENT
        else 0.0
    )
