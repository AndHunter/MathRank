"""Math-aware lexical tokens that preserve operators, relations, and constraints."""

from __future__ import annotations

import re

from .text import MATH_RE, WORD_RE

MATH_LEX = re.compile(
    r"\\[A-Za-z]+|<=|>=|!=|==|\d+(?:\.\d+)?|[A-Za-zα-ωΑ-Ω]+|[^\s]", re.UNICODE
)
ALIASES = {
    r"\le": "<=",
    r"\leq": "<=",
    r"\leqslant": "<=",
    "≤": "<=",
    r"\ge": ">=",
    r"\geq": ">=",
    r"\geqslant": ">=",
    "≥": ">=",
    r"\ne": "!=",
    r"\neq": "!=",
    "≠": "!=",
    r"\cdot": "*",
    r"\times": "*",
    "×": "*",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
}
RELATIONS = {
    "=",
    "<",
    ">",
    "<=",
    ">=",
    "!=",
    "==",
    r"\in",
    r"\notin",
    r"\subset",
    r"\subseteq",
    r"\mid",
    "∈",
    "∉",
}
BRACKETS = {"(", ")", "[", "]", "{", "}", "|"}
OPERATORS = {"+", "-", "*", "/", "^", "_", "!", ":", ";", ",", "±", "÷"}
FORMAT_COMMANDS = {r"\left", r"\right", r"\big", r"\Big", r"\bigl", r"\bigr"}
PLAIN_OPERATORS = re.compile(r"<=|>=|!=|[≤≥≠=<>±×÷]")


class MathTokenizer:
    def __init__(
        self, normalize_notation: bool = True, canonicalize_variables: bool = False
    ):
        self.normalize_notation = normalize_notation
        self.canonicalize_variables = canonicalize_variables

    def _math_tokens(self, expression: str, variables: dict[str, str]) -> list[str]:
        result = []
        for raw in MATH_LEX.findall(expression):
            if raw in FORMAT_COMMANDS:
                continue
            token = ALIASES.get(raw, raw) if self.normalize_notation else raw
            if token in RELATIONS:
                result.append("M:REL:" + token)
            elif token in BRACKETS:
                result.append("M:BRACKET:" + token)
            elif token in OPERATORS:
                result.append("M:OP:" + token)
            elif token.isdigit() or re.fullmatch(r"\d+\.\d+", token):
                result.append("M:NUM:" + token)
            elif re.fullmatch(r"[A-Za-z]", token):
                if self.canonicalize_variables:
                    variables.setdefault(token, f"v{len(variables)}")
                    token = variables[token]
                result.append("M:VAR:" + token)
            elif token.startswith("\\"):
                result.append("M:CMD:" + token[1:])
            else:
                result.append("M:SYM:" + token)
        return result

    def __call__(self, text: str) -> list[str]:
        output = []
        variables: dict[str, str] = {}
        start = 0
        for match in MATH_RE.finditer(text):
            plain = text[start : match.start()]
            output.extend("W:" + word.casefold() for word in WORD_RE.findall(plain))
            output.extend("M:PLAIN:" + op for op in PLAIN_OPERATORS.findall(plain))
            expression = next(value for value in match.groups() if value is not None)
            math = self._math_tokens(expression, variables)
            output.extend(math)
            output.extend("MB:" + a + "|" + b for a, b in zip(math, math[1:]))
            start = match.end()
        plain = text[start:]
        output.extend("W:" + word.casefold() for word in WORD_RE.findall(plain))
        output.extend("M:PLAIN:" + op for op in PLAIN_OPERATORS.findall(plain))
        return output
