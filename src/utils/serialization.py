"""Versioned JSON representation of supported SymPy expressions."""

import re
from typing import Any

import sympy as sp

from sema.mathematics.simplest_equations.elliptic import (
    JacobiNormal,
    JacobiNormalPrime,
    JacobiSN,
    JacobiSNPrime,
    QuarticQ,
    QuarticQPrime,
    WeierstrassP,
    WeierstrassPPrime,
)

_OPERATIONS = {
    cls.__name__: cls
    for cls in (
        sp.Add,
        sp.Mul,
        sp.Pow,
        sp.Tuple,
        sp.exp,
        sp.log,
        sp.Abs,
        sp.sin,
        sp.cos,
        sp.acos,
        sp.sinh,
        sp.cosh,
        sp.tanh,
        sp.coth,
        sp.tan,
        JacobiNormal,
        JacobiNormalPrime,
        JacobiSN,
        JacobiSNPrime,
        QuarticQ,
        QuarticQPrime,
        WeierstrassP,
        WeierstrassPPrime,
        sp.atan2,
        sp.re,
        sp.im,
        sp.Eq,
        sp.Ne,
        sp.Lt,
        sp.Le,
        sp.Gt,
        sp.Ge,
        sp.And,
        sp.Or,
        sp.Not,
    )
}
_CONSTANTS = {
    "true": sp.S.true,
    "false": sp.S.false,
    "I": sp.I,
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "-oo": -sp.oo,
    "zoo": sp.zoo,
    "nan": sp.nan,
}


def encode(expression: sp.Basic) -> dict[str, Any]:
    if isinstance(expression, sp.CRootOf):
        return {
            "op": "algebraic_root",
            "coefficients": [str(value) for value in expression.poly.all_coeffs()],
            "index": int(expression.index),
        }
    if isinstance(expression, sp.Symbol):
        return {
            "op": "dummy" if isinstance(expression, sp.Dummy) else "symbol",
            "name": expression.name,
            "real": expression.is_real is True,
            "nonzero": expression.is_nonzero is True,
            "positive": expression.is_positive is True,
        }
    if isinstance(expression, sp.Rational):
        return {
            "op": "rational",
            "numerator": str(expression.p),
            "denominator": str(expression.q),
        }
    if expression in _CONSTANTS.values():
        return {"op": "constant", "name": sp.sstr(expression)}
    name = expression.func.__name__
    if name in _OPERATIONS:
        return {"op": name, "args": [encode(arg) for arg in expression.args]}
    raise ValueError(f"expression type {name} is outside the report AST")


def decode(node: dict[str, Any]) -> sp.Basic:
    symbols: dict[tuple[str, str, bool, bool, bool], sp.Symbol] = {}
    remaining = 20_000

    def visit(item: Any, depth: int) -> sp.Basic:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 64 or not isinstance(item, dict):
            raise ValueError("invalid AST size or structure")
        op = item.get("op")
        if not isinstance(op, str):
            raise ValueError("invalid AST operation")
        if op in {"symbol", "dummy"}:
            name, real, nonzero = (
                item.get("name"),
                item.get("real"),
                item.get("nonzero"),
            )
            positive = item.get("positive", False)
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", name)
                or type(real) is not bool
                or type(nonzero) is not bool
                or type(positive) is not bool
            ):
                raise ValueError("invalid AST symbol")
            key = (op, name, real, nonzero, positive)
            if key not in symbols:
                cls = sp.Dummy if op == "dummy" else sp.Symbol
                symbols[key] = cls(
                    name,
                    real=True if real else None,
                    nonzero=True if nonzero else None,
                    positive=True if positive else None,
                )
            return symbols[key]
        if op == "rational":
            n, d = item.get("numerator"), item.get("denominator")
            if (
                not isinstance(n, str)
                or not re.fullmatch(r"-?\d{1,1024}", n)
                or not isinstance(d, str)
                or not re.fullmatch(r"[1-9]\d{0,1023}", d)
            ):
                raise ValueError("invalid AST rational")
            return sp.Rational(int(n), int(d))
        if op == "algebraic_root":
            coefficients, index = item.get("coefficients"), item.get("index")
            if (
                not isinstance(coefficients, list)
                or not 2 <= len(coefficients) <= 17
                or not all(
                    isinstance(c, str) and re.fullmatch(r"-?\d{1,128}", c)
                    for c in coefficients
                )
                or int(coefficients[0]) == 0
                or type(index) is not int
                or not 0 <= index < len(coefficients) - 1
            ):
                raise ValueError("invalid algebraic root")
            x = sp.Symbol("x")
            return sp.CRootOf(sp.Poly.from_list(list(map(int, coefficients)), x), index)
        if (
            op == "constant"
            and isinstance(item.get("name"), str)
            and item["name"] in _CONSTANTS
        ):
            return _CONSTANTS[item["name"]]
        args = item.get("args")
        if op not in _OPERATIONS or not isinstance(args, list):
            raise ValueError("unsupported AST operation")
        try:
            return _OPERATIONS[op](
                *(visit(arg, depth + 1) for arg in args), evaluate=False
            )
        except (TypeError, ValueError) as error:
            raise ValueError("invalid AST arguments") from error

    return visit(node, 0)


def math_json(value: Any) -> Any:
    if isinstance(value, sp.Basic):
        try:
            structure = encode(value)
        except ValueError:
            structure = None
        return {"text": sp.sstr(value), "latex": sp.latex(value), "ast": structure}
    if isinstance(value, (tuple, list)):
        return [math_json(item) for item in value]
    if isinstance(value, dict):
        return {key: math_json(item) for key, item in value.items()}
    return value
