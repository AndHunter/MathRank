"""Five way directional relation labels."""

from __future__ import annotations

from enum import Enum


class Relation(str, Enum):
    EQUIVALENT = "EQUIVALENT"
    FORWARD = "FORWARD"
    REVERSE = "REVERSE"
    INCOMPARABLE = "INCOMPARABLE"
    UNKNOWN = "UNKNOWN"


def classify(forward: str, reverse: str) -> Relation:
    if "unknown" in (forward, reverse):
        return Relation.UNKNOWN
    if forward == "unsat" and reverse == "unsat":
        return Relation.EQUIVALENT
    if forward == "unsat":
        return Relation.FORWARD
    if reverse == "unsat":
        return Relation.REVERSE
    return Relation.INCOMPARABLE
