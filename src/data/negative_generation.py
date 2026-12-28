"""Verified easy, medium and controlled hard negatives for synthetic algebra."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict

from src.features.equivalence import Verdict, check_equivalence
from src.preprocessing.math_parser import parse_problem

from .positive_generation import GeneratedGroup


def _rng(seed: int, group_id: str) -> random.Random:
    value = hashlib.sha256(f"{seed}|{group_id}|negatives".encode()).hexdigest()
    return random.Random(int(value[:16], 16))


def select_cross_group_negatives(
    groups: list[GeneratedGroup], seed: int
) -> dict[str, dict]:
    by_kind = defaultdict(list)
    for group in groups:
        by_kind[group.template_family].append(group)
    result = {}
    for group in groups:
        rng = _rng(seed, group.group_id)
        medium_pool = [
            x
            for x in by_kind[group.template_family]
            if x.group_id != group.group_id
            and x.query_signature != group.query_signature
        ]
        easy_pool = [
            x
            for x in groups
            if x.template_family != group.template_family
            and x.query_signature != group.query_signature
        ]
        if not medium_pool or len(easy_pool) < 2:
            raise ValueError("Insufficient disjoint negative groups")
        rng.shuffle(medium_pool)
        rng.shuffle(easy_pool)
        chosen = {
            "medium": medium_pool[0],
            "easy_1": easy_pool[0],
            "easy_2": easy_pool[1],
        }
        anchor = parse_problem(group.query)
        for role, candidate in chosen.items():
            verdict = check_equivalence(
                anchor, parse_problem(candidate.positive)
            ).verdict
            if verdict != Verdict.NON_EQUIVALENT:
                raise ValueError(
                    f"Unverified {role} negative for {group.group_id}: {verdict}"
                )
        result[group.group_id] = chosen
    return result
