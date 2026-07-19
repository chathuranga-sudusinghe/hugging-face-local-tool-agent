"""Small, deterministic tools exposed by the local agent."""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import datetime
from typing import Callable


MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 64
_ARITHMETIC_SYNTAX = re.compile(r"[0-9eE+\-*/().\s]+")

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _parse_expression(expression: str) -> ast.Expression:
    if (
        not expression
        or len(expression) > MAX_EXPRESSION_LENGTH
        or _ARITHMETIC_SYNTAX.fullmatch(expression) is None
    ):
        raise ValueError("invalid expression")

    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("invalid expression") from exc

    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("expression is too complex")
    return tree


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("only real numbers are allowed")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("numbers must be finite")
        return value

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        operation = _BINARY_OPERATORS[type(node.op)]
        result = operation(_evaluate(node.left), _evaluate(node.right))
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("result must be finite")
        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operation = _UNARY_OPERATORS[type(node.op)]
        return operation(_evaluate(node.operand))

    raise ValueError("unsupported expression")


def _validate(node: ast.AST) -> None:
    """Validate structure without executing it, including division by zero."""
    if isinstance(node, ast.Expression):
        _validate(node.body)
        return
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("only real numbers are allowed")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("numbers must be finite")
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        _validate(node.left)
        _validate(node.right)
        return
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        _validate(node.operand)
        return
    raise ValueError("unsupported expression")


def is_arithmetic_expression(expression: str) -> bool:
    """Return True only for a complete, supported calculation with a binary operator."""
    try:
        tree = _parse_expression(expression.strip())
        if not any(isinstance(node, ast.BinOp) for node in ast.walk(tree)):
            return False
        _validate(tree)
    except (ValueError, TypeError):
        return False
    return True


def calculator(expression: str) -> str:
    """Evaluate numbers with +, -, *, /, unary signs, and parentheses."""
    try:
        result = _evaluate(_parse_expression(expression.strip()))
    except ZeroDivisionError:
        return "Calculator error: division by zero."
    except (ArithmeticError, ValueError, TypeError):
        return "Invalid calculator expression."
    return str(result)


def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_project_info() -> str:
    """Return a concise description of this project."""
    return (
        "Hugging Face Local Tool Agent runs TinyLlama locally and routes simple "
        "requests to calculator, time, and project-information tools."
    )
