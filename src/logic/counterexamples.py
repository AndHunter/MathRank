"""Counterexample extraction and replay."""

from __future__ import annotations

import z3


def extract_counterexample(
    model: z3.ModelRef,
    symbols: dict[str, z3.ArithRef],
    antecedent: z3.BoolRef,
    consequent: z3.BoolRef,
) -> dict[str, str]:
    values = {
        name: model.eval(symbol, model_completion=True)
        for name, symbol in symbols.items()
    }
    substitutions = [(symbols[name], value) for name, value in values.items()]
    if not z3.is_true(z3.simplify(z3.substitute(antecedent, *substitutions))):
        raise RuntimeError("Counterexample does not satisfy antecedent")
    if not z3.is_false(z3.simplify(z3.substitute(consequent, *substitutions))):
        raise RuntimeError("Counterexample does not falsify consequent")
    return {name: str(value) for name, value in values.items()}
