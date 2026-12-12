"""Python calculation tool (B5.3): the LLM writes the arithmetic, Python does it.

    calculate("(5363 - 4869) / 4869 * 100")  -> 10.145820...

Only numbers, + - * / ** %, parentheses and a few functions (abs, round, min, max, sum, avg) are
allowed: the expression is parsed with ``ast`` and walked, never passed to ``eval``. Commas inside
numbers ("1,577") and "$" are removed first, so the LLM can copy figures as printed.
"""

import ast
import math
import operator
import re

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": lambda *a: sum(a),
          "avg": lambda *a: sum(a) / len(a), "mean": lambda *a: sum(a) / len(a)}
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
MAX_LENGTH = 300


class CalcError(ValueError):
    pass


def calculate(expression: str) -> float:
    expr = _THOUSANDS.sub("", expression.replace("$", "")).strip()
    if not expr or len(expr) > MAX_LENGTH:
        raise CalcError("empty or too long")
    try:
        value = _eval(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, TypeError, OverflowError) as e:
        raise CalcError(str(e)) from e
    if not math.isfinite(value):
        raise CalcError("not a finite number")
    return float(value)


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and node.args):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise CalcError(f"not allowed: {ast.dump(node)[:60]}")


def format_result(value: float) -> str:
    """Up to 6 decimals, no float noise: 10.14582, 1577.0 -> 1577."""
    return str(int(value)) if value == int(value) else f"{value:.6f}".rstrip("0").rstrip(".")
