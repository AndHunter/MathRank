"""Sound directional checks by refuting A and not B in Z3."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter

import z3

from .cache import VerificationCache
from .counterexamples import extract_counterexample
from .expressions import Formula
from .parser import parse_formula
from .relations import Relation, classify

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DirectionResult:
    status: str
    counterexample: dict[str, str] | None
    elapsed_ms: float


@dataclass(frozen=True)
class RelationResult:
    relation: Relation
    forward: DirectionResult
    reverse: DirectionResult


class Verifier:
    def __init__(self, timeout_ms: int = 1000, cache_capacity: int = 10000):
        if not 1 <= timeout_ms <= 60000:
            raise ValueError("Timeout must be 1..60000 ms")
        self.timeout_ms = timeout_ms
        self.cache = VerificationCache(cache_capacity)
        self.solver_calls = 0
        self.cache_hits = 0
        self.verify_seconds = 0.0

    def implies(self, a: Formula, b: Formula) -> DirectionResult:
        if (a.logic, a.variables) != (b.logic, b.variables):
            raise ValueError("Domain and variable signature must match")
        key = (a, b, self.timeout_ms)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        antecedent, symbols = parse_formula(a)
        consequent, _ = parse_formula(b)
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        solver.add(antecedent, z3.Not(consequent))
        start = perf_counter()
        status = str(solver.check())
        elapsed = perf_counter() - start
        self.solver_calls += 1
        self.verify_seconds += elapsed
        logger.debug(
            "SMT implication check status=%s elapsed_ms=%.3f", status, elapsed * 1000
        )
        if status == "unknown":
            logger.warning(
                "SMT implication unresolved within timeout_ms=%d", self.timeout_ms
            )
        witness = (
            extract_counterexample(solver.model(), symbols, antecedent, consequent)
            if status == "sat"
            else None
        )
        result = DirectionResult(status, witness, elapsed * 1000)
        self.cache.put(key, result)
        return result

    def relation(self, a: Formula, b: Formula) -> RelationResult:
        forward = self.implies(a, b)
        reverse = self.implies(b, a)
        return RelationResult(
            classify(forward.status, reverse.status), forward, reverse
        )

    def degeneracy(self, a: Formula) -> str:
        expression, _ = parse_formula(a)
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        solver.add(expression)
        sat = str(solver.check())
        solver.reset()
        solver.add(z3.Not(expression))
        negated = str(solver.check())
        if sat == "unsat":
            return "CONTRADICTION"
        if negated == "unsat":
            return "TAUTOLOGY"
        if "unknown" in (sat, negated):
            return "UNKNOWN"
        return "ORDINARY"
