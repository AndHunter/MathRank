"""Typed formula input and conservative resource limits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Formula:
    text: str
    logic: str
    variables: tuple[str, ...] = ("x", "y")

    def __post_init__(self) -> None:
        if self.logic not in {"QF_LIA", "QF_LRA"}:
            raise ValueError("Only QF_LIA and QF_LRA are supported")
        if not self.variables or len(set(self.variables)) != len(self.variables):
            raise ValueError("Variable names must be distinct")
        if len(self.variables) > 4 or any(
            not name.isidentifier() for name in self.variables
        ):
            raise ValueError("Invalid variable signature")
        if len(self.text) > 512 or not self.text.strip():
            raise ValueError("Formula is empty or too long")
