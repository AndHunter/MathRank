"""Bounded algebra/LaTeX parser; no eval, SymPy string parser, or arbitrary code."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import sympy as sp
from sympy.core.relational import Relational

from .text import formulas


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class ParseLimits:
    max_chars: int = 512
    max_tokens: int = 160
    max_depth: int = 24
    max_operations: int = 160
    max_digits: int = 12
    max_exponent: int = 8
    max_formulas: int = 16


@dataclass(frozen=True)
class ParsedFormula:
    raw: str
    status: str
    value: object | None = None
    reason: str = ""


@dataclass(frozen=True)
class ParsedProblem:
    text: str
    status: str
    main: object | None
    main_raw: str
    constraints: tuple[Relational, ...]
    formulas: tuple[ParsedFormula, ...]
    reason: str = ""


_TOKEN = re.compile(
    r"\s+|\\[A-Za-z]+|(?:\d+\.\d+|\d+)|[A-Za-z]+|<=|>=|!=|==|[+\-*/^=<>()[\]{}|,]",
    re.ASCII,
)
_COMMANDS = {
    r"\frac": "FRAC",
    r"\dfrac": "FRAC",
    r"\tfrac": "FRAC",
    r"\sin": "SIN",
    r"\cos": "COS",
    r"\sqrt": "SQRT",
    r"\cdot": "*",
    r"\times": "*",
    r"\le": "<=",
    r"\leq": "<=",
    r"\leqslant": "<=",
    r"\ge": ">=",
    r"\geq": ">=",
    r"\geqslant": ">=",
    r"\ne": "!=",
    r"\neq": "!=",
    r"\left": "",
    r"\right": "",
    r"\,": "",
    r"\pi": "PI",
}
_RELATIONS = {"=", "==", "!=", "<", "<=", ">", ">="}


def _tokenize(raw: str, limits: ParseLimits) -> list[str]:
    expression = unicodedata.normalize("NFC", raw).strip()
    expression = (
        expression.replace("≤", "<=")
        .replace("≥", ">=")
        .replace("≠", "!=")
        .replace("−", "-")
        .replace("×", "*")
    )
    if len(expression) > limits.max_chars:
        raise ParseError("character_limit")
    tokens = []
    pos = 0
    while pos < len(expression):
        match = _TOKEN.match(expression, pos)
        if match is None:
            raise ParseError(f"unsupported_character:{expression[pos]!r}")
        item = match.group()
        pos = match.end()
        if item.isspace():
            continue
        if item.startswith("\\"):
            if item not in _COMMANDS:
                raise ParseError(f"unsupported_command:{item}")
            item = _COMMANDS[item]
            if not item:
                continue
        elif item.isalpha() and len(item) > 1:
            item = {"sin": "SIN", "cos": "COS", "sqrt": "SQRT", "pi": "PI"}.get(
                item, "BAD"
            )
            if item == "BAD":
                raise ParseError("multi_letter_identifier")
        if item[0].isdigit() and len(item.replace(".", "")) > limits.max_digits:
            raise ParseError("number_limit")
        tokens.append(item)
        if len(tokens) > limits.max_tokens:
            raise ParseError("token_limit")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], limits: ParseLimits):
        self.tokens = tokens
        self.limits = limits
        self.pos = 0
        self.depth = 0
        self.operations = 0
        self.symbols: dict[str, sp.Symbol] = {}
        self.in_absolute = 0

    def peek(self) -> str:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if not token or (expected is not None and token != expected):
            raise ParseError(f"expected:{expected or 'token'}")
        self.pos += 1
        return token

    def bump(self):
        self.operations += 1
        if self.operations > self.limits.max_operations:
            raise ParseError("operation_limit")

    def nested(self, fn):
        self.depth += 1
        if self.depth > self.limits.max_depth:
            raise ParseError("depth_limit")
        try:
            return fn()
        finally:
            self.depth -= 1

    def parse(self) -> object:
        if not self.tokens:
            raise ParseError("empty_expression")
        left = self.sum()
        relations = []
        while self.peek() in _RELATIONS:
            operator = self.take()
            right = self.sum()
            self.bump()
            relation_type = {
                "=": sp.Eq,
                "==": sp.Eq,
                "!=": sp.Ne,
                "<": sp.Lt,
                "<=": sp.Le,
                ">": sp.Gt,
                ">=": sp.Ge,
            }[operator]
            relations.append(relation_type(left, right, evaluate=False))
            left = right
        if self.peek():
            raise ParseError(f"trailing_token:{self.peek()}")
        return (
            tuple(relations)
            if len(relations) > 1
            else relations[0]
            if relations
            else left
        )

    def sum(self) -> sp.Expr:
        left = self.product()
        while self.peek() in {"+", "-"}:
            operator = self.take()
            right = self.product()
            self.bump()
            left = sp.Add(
                left,
                right if operator == "+" else sp.Mul(-1, right, evaluate=False),
                evaluate=False,
            )
        return left

    def product(self) -> sp.Expr:
        left = self.unary()
        while True:
            operator = self.peek()
            if operator in {"*", "/"}:
                self.take()
            elif self._starts_atom(operator) and not (
                operator == "|" and self.in_absolute
            ):
                operator = "*"
            else:
                break
            right = self.unary()
            self.bump()
            left = (
                sp.Mul(left, right, evaluate=False)
                if operator == "*"
                else sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False)
            )
        return left

    @staticmethod
    def _starts_atom(token: str) -> bool:
        return bool(token) and (
            token[0].isdigit()
            or token in {"(", "{", "[", "|", "FRAC", "SIN", "COS", "SQRT", "PI"}
            or (len(token) == 1 and token.isalpha())
        )

    def unary(self) -> sp.Expr:
        if self.peek() == "+":
            self.take()
            return self.nested(self.unary)
        if self.peek() == "-":
            self.take()
            self.bump()
            return sp.Mul(-1, self.nested(self.unary), evaluate=False)
        return self.power()

    def power(self) -> sp.Expr:
        base = self.atom()
        if self.peek() == "^":
            self.take()
            exponent = self._integer_exponent()
            self.bump()
            return sp.Pow(base, exponent, evaluate=False)
        return base

    def _integer_exponent(self) -> int:
        bracket = self.peek() in {"{", "("}
        if bracket:
            opening = self.take()
        sign = -1 if self.peek() == "-" and self.take() else 1
        value = self.take()
        if not value.isdigit() or len(value) > 2:
            raise ParseError("non_integer_exponent")
        if bracket:
            self.take("}" if opening == "{" else ")")
        exponent = sign * int(value)
        if abs(exponent) > self.limits.max_exponent:
            raise ParseError("exponent_limit")
        return exponent

    def _group(self) -> sp.Expr:
        opening = self.take()
        closing = {"(": ")", "{": "}", "[": "]"}.get(opening)
        if closing is None:
            raise ParseError("expected_group")
        result = self.nested(self.sum)
        self.take(closing)
        return result

    def atom(self) -> sp.Expr:
        item = self.peek()
        if not item:
            raise ParseError("missing_operand")
        if item[0].isdigit():
            self.take()
            return sp.Rational(item)
        if item in {"(", "{", "["}:
            return self._group()
        if item == "|":
            self.take()
            self.in_absolute += 1
            try:
                value = self.nested(self.sum)
            finally:
                self.in_absolute -= 1
            self.take("|")
            self.bump()
            return sp.Abs(value, evaluate=False)
        if item == "FRAC":
            self.take()
            if self.peek() != "{":
                raise ParseError("fraction_requires_braces")
            numerator = self._group()
            if self.peek() != "{":
                raise ParseError("fraction_requires_braces")
            denominator = self._group()
            self.bump()
            return sp.Mul(
                numerator, sp.Pow(denominator, -1, evaluate=False), evaluate=False
            )
        if item in {"SIN", "COS", "SQRT"}:
            self.take()
            exponent = None
            if self.peek() == "^":
                self.take()
                exponent = self._integer_exponent()
            argument = self.nested(self.atom)
            self.bump()
            function = {"SIN": sp.sin, "COS": sp.cos, "SQRT": sp.sqrt}[item]
            value = (
                function(argument, evaluate=False)
                if item != "SQRT"
                else sp.Pow(argument, sp.Rational(1, 2), evaluate=False)
            )
            return (
                sp.Pow(value, exponent, evaluate=False)
                if exponent is not None
                else value
            )
        if item == "PI":
            self.take()
            return sp.pi
        if len(item) == 1 and item.isalpha():
            self.take()
            if item not in self.symbols:
                if len(self.symbols) >= 8:
                    raise ParseError("variable_limit")
                self.symbols[item] = sp.Symbol(item, real=True)
            return self.symbols[item]
        raise ParseError(f"unsupported_token:{item}")


def parse_formula(raw: str, limits: ParseLimits = ParseLimits()) -> ParsedFormula:
    try:
        tokens = _tokenize(raw, limits)
        value = _Parser(tokens, limits).parse()
        return ParsedFormula(raw, "parsed", value)
    except (
        ParseError,
        TypeError,
        ValueError,
        RecursionError,
        NotImplementedError,
    ) as error:
        return ParsedFormula(raw, "unsupported", None, str(error)[:160])


def _complexity(value: object) -> int:
    if isinstance(value, tuple):
        return sum(_complexity(item) for item in value)
    return 1 + sum(1 for _ in sp.preorder_traversal(value))


def parse_problem(text: str, limits: ParseLimits = ParseLimits()) -> ParsedProblem:
    found = formulas(text)
    if not found:
        return ParsedProblem(
            text, "unsupported", None, "", (), (), "no_math_delimiters"
        )
    if len(found) > limits.max_formulas:
        return ParsedProblem(
            text, "unsupported", None, "", (), (), "formula_count_limit"
        )
    parsed = tuple(parse_formula(item["latex"], limits) for item in found)
    successful = [item for item in parsed if item.status == "parsed"]
    if not successful:
        return ParsedProblem(
            text, "unsupported", None, "", (), parsed, "no_supported_formula"
        )
    constraints = tuple(
        item.value for item in successful if isinstance(item.value, sp.Ne)
    )
    candidates = [item for item in successful if not isinstance(item.value, sp.Ne)]
    if not candidates:
        candidates = successful
        constraints = ()
    equations = [item for item in candidates if isinstance(item.value, sp.Eq)]
    if len(equations) >= 2:
        main = tuple(item.value for item in equations[:2])
        main_raw = " ; ".join(item.raw for item in equations[:2])
    else:
        chosen = max(
            candidates,
            key=lambda item: (
                isinstance(item.value, (Relational, tuple)),
                _complexity(item.value),
                len(item.raw),
            ),
        )
        main, main_raw = chosen.value, chosen.raw
    return ParsedProblem(text, "parsed", main, main_raw, constraints, parsed)
