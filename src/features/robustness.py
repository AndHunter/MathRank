"""Predeclared controlled transformations and their exact expected semantics."""

from __future__ import annotations

from .equivalence import Verdict

# Each label follows from polynomial identity, exact solution set, or domain algebra.
ROBUSTNESS_CASES = [
    (
        "variable_rename",
        "$x^2+2x+1$",
        "$z^2+2z+1$",
        Verdict.EQUIVALENT,
        "bijective variable rename",
    ),
    ("commute_add", "$x+7$", "$7+x$", Verdict.EQUIVALENT, "commutativity of addition"),
    (
        "commute_multiply",
        "$2(x+3)$",
        "$(x+3)2$",
        Verdict.EQUIVALENT,
        "commutativity of multiplication",
    ),
    (
        "expand",
        "$(x+3)(x+4)$",
        "$x^2+7x+12$",
        Verdict.EQUIVALENT,
        "polynomial expansion",
    ),
    ("factor", "$x^2-9$", "$(x-3)(x+3)$", Verdict.EQUIVALENT, "difference of squares"),
    (
        "equation_scale",
        "$2x+4=10$",
        "$x=3$",
        Verdict.EQUIVALENT,
        "same real solution set",
    ),
    (
        "inequality_reverse",
        "$-2x<6$",
        "$x>-3$",
        Verdict.EQUIVALENT,
        "division by negative reverses sign",
    ),
    (
        "domain_preserved",
        "$\\frac{x^2-1}{x-1}$ for $x\\ne 1$",
        "$x+1$ for $x\\ne 1$",
        Verdict.EQUIVALENT,
        "same function and excluded point",
    ),
    (
        "domain_removed",
        "$\\frac{x^2-1}{x-1}$",
        "$x+1$",
        Verdict.NON_EQUIVALENT,
        "left undefined at x=1",
    ),
    (
        "coefficient_changed",
        "$2x+4=10$",
        "$2x+4=11$",
        Verdict.NON_EQUIVALENT,
        "different real solutions",
    ),
    (
        "relation_changed",
        "$x<3$",
        "$x>3$",
        Verdict.NON_EQUIVALENT,
        "different real solution sets",
    ),
    (
        "extraneous_root",
        "$x^2=1$",
        "$x=1$",
        Verdict.NON_EQUIVALENT,
        "left additionally has x=-1",
    ),
    (
        "strict_boundary",
        "$|x-5|\\le 2$",
        "$3<x<7$",
        Verdict.NON_EQUIVALENT,
        "boundaries differ",
    ),
    (
        "unsupported_general",
        "$\\sum_{i=1}^{n}i$",
        "$n(n+1)/2$",
        Verdict.UNKNOWN,
        "summation outside grammar",
    ),
]
