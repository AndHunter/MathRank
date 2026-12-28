"""Bounded AST parser; never evaluates source code or accepts function calls."""

from __future__ import annotations

import ast

import z3

from .expressions import Formula


class FormulaSyntaxError(ValueError):
    pass


def parse_formula(formula: Formula) -> tuple[z3.BoolRef, dict[str, z3.ArithRef]]:
    try:
        tree = ast.parse(formula.text, mode="eval")
    except SyntaxError as exc:
        raise FormulaSyntaxError(str(exc)) from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise FormulaSyntaxError("Formula exceeds AST node limit")
    symbols = {
        name: (z3.Int(name) if formula.logic == "QF_LIA" else z3.Real(name))
        for name in formula.variables
    }

    def arith(node: ast.AST) -> tuple[z3.ArithRef | int, bool]:
        if isinstance(node, ast.Name) and node.id in symbols:
            return symbols[node.id], True
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if abs(node.value) > 10000:
                raise FormulaSyntaxError("Constant exceeds magnitude limit")
            return node.value, False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value, has_symbol = arith(node.operand)
            return (+value if isinstance(node.op, ast.UAdd) else -value), has_symbol
        if isinstance(node, ast.BinOp):
            left, left_symbol = arith(node.left)
            right, right_symbol = arith(node.right)
            if isinstance(node.op, ast.Add):
                return left + right, left_symbol or right_symbol
            if isinstance(node.op, ast.Sub):
                return left - right, left_symbol or right_symbol
            if isinstance(node.op, ast.Mult) and not (left_symbol and right_symbol):
                return left * right, left_symbol or right_symbol
        raise FormulaSyntaxError("Only bounded linear integer arithmetic is accepted")

    def boolean(node: ast.AST) -> z3.BoolRef:
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return z3.BoolVal(node.value)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            values = [boolean(value) for value in node.values]
            return z3.And(values) if isinstance(node.op, ast.And) else z3.Or(values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return z3.Not(boolean(node.operand))
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == len(node.comparators) == 1
        ):
            left, _ = arith(node.left)
            right, _ = arith(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                value = left < right
                return z3.BoolVal(value) if isinstance(value, bool) else value
            if isinstance(op, ast.LtE):
                value = left <= right
                return z3.BoolVal(value) if isinstance(value, bool) else value
            if isinstance(op, ast.Gt):
                value = left > right
                return z3.BoolVal(value) if isinstance(value, bool) else value
            if isinstance(op, ast.GtE):
                value = left >= right
                return z3.BoolVal(value) if isinstance(value, bool) else value
            if isinstance(op, ast.Eq):
                return (
                    left == right
                    if isinstance(left, z3.ArithRef) or isinstance(right, z3.ArithRef)
                    else z3.BoolVal(left == right)
                )
            if isinstance(op, ast.NotEq):
                return (
                    left != right
                    if isinstance(left, z3.ArithRef) or isinstance(right, z3.ArithRef)
                    else z3.BoolVal(left != right)
                )
        raise FormulaSyntaxError("Expected a Boolean formula with simple comparisons")

    try:
        return boolean(tree.body), symbols
    except z3.Z3Exception as exc:
        raise FormulaSyntaxError(str(exc)) from exc
