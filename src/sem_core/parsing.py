"""Small allowlisted mathematical expression parser for JSON input."""

from __future__ import annotations

import ast
import operator
import re

import sympy as sp

from sem_core.domain import LimitError, Limits, SEMError

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,47}\Z")
_DECIMAL = re.compile(r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]{1,3})?\Z", re.I)
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_COMPARE = {ast.Eq: sp.Eq, ast.NotEq: sp.Ne, ast.Lt: sp.Lt, ast.LtE: sp.Le,
            ast.Gt: sp.Gt, ast.GtE: sp.Ge}
_FUNCTIONS = {
    "exp": sp.exp, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "coth": sp.coth,
    "log": sp.log, "atan": sp.atan, "abs": sp.Abs, "Abs": sp.Abs, "conjugate": sp.conjugate,
}
_RESERVED = frozenset((*_FUNCTIONS, "D", "diff", "I", "pi", "E"))


def checked_name(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _RESERVED:
        raise SEMError(f"invalid or reserved symbol name: {name!r}")
    return name


class MathParser:
    def __init__(self, symbols=(), dependent=None, limits=Limits()):
        self.symbols = {str(symbol): symbol for symbol in symbols}
        self.dependent = dependent
        self.limits = limits

    def parse(self, expression):
        if type(expression) is int:
            self._size(expression)
            return sp.Integer(expression)
        if not isinstance(expression, str) or len(expression) > 8192:
            raise SEMError("expected a short mathematical string or integer")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise SEMError("invalid mathematical syntax") from exc
        if sum(1 for _ in ast.walk(tree)) > 1024:
            raise LimitError("mathematical syntax exceeds the node budget")
        source = expression.strip()
        return self._visit(tree.body, source, 0)

    @staticmethod
    def _size(value):
        if isinstance(value, (int, sp.Integer)) and int(value).bit_length() > 8192:
            raise LimitError("integer literal or result is too large")

    def _visit(self, node, source, depth):
        if depth > 48:
            raise LimitError("mathematical syntax is too deeply nested")

        def parse(child):
            return self._visit(child, source, depth+1)

        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                value = sp.Integer(node.value)
                self._size(value)
                return value
            if type(node.value) is float:
                # The source token preserves the decimal value already rounded in the AST.
                token = ast.get_source_segment(source, node)
                if token and len(token) < 100 and _DECIMAL.fullmatch(token):
                    return sp.Rational(token)
        elif isinstance(node, ast.Name):
            table = {**self.symbols, "pi": sp.pi, "I": sp.I, "E": sp.E}
            if node.id in table:
                return table[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = parse(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = parse(node.left), parse(node.right)
            if not all(isinstance(value, sp.Expr) for value in (left, right)):
                raise SEMError("arithmetic requires mathematical expressions")
            if isinstance(node.op, ast.Pow):
                if right.is_Rational is not True or abs(right) > 1024 or right.q > 1024:
                    raise LimitError("exponent must be a bounded exact rational")
                if abs(right) > 1 and left.is_Rational:
                    size = max(abs(int(left.p)).bit_length(), int(left.q).bit_length())
                    if size*abs(right) > 8192:
                        raise LimitError("power exceeds the integer size limit")
            if isinstance(node.op, ast.Div):
                if right.is_zero:
                    raise SEMError("division by zero")
                # Preserve a domain restriction even if downstream algebra
                # cancels the quotient.
                return sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False) if right.free_symbols else left/right
            if isinstance(node.op, ast.Pow) and right.is_negative and left.free_symbols:
                return sp.Pow(left, right, evaluate=False)
            value = _BINARY[type(node.op)](left, right)
            if value.is_Rational:
                self._size(value.p)
                self._size(value.q)
            return value
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return _COMPARE[type(node.ops[0])](parse(node.left), parse(node.comparators[0]))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in _FUNCTIONS and len(node.args) == 1:
                return _FUNCTIONS[name](parse(node.args[0]))
            if self.dependent is not None and name == self.dependent.func.__name__:
                if tuple(parse(item) for item in node.args) == self.dependent.args:
                    return self.dependent
                raise SEMError("dependent function must use the declared coordinate arguments")
            if name in {"D", "diff"}:
                return self._derivative(tuple(parse(item) for item in node.args))
        raise SEMError(f"unsupported mathematical syntax: {type(node).__name__}")

    def _derivative(self, args):
        if len(args) < 2 or self.dependent is None or args[0] != self.dependent:
            raise SEMError("derivatives must directly apply to the dependent function")
        variables = []
        for value in args[1:]:
            if value in self.dependent.args:
                variables.append((value, 1))
            elif isinstance(value, sp.Integer) and value > 0 and variables and variables[-1][1] == 1:
                coordinate, _ = variables[-1]
                self.limits.check_order(int(value))
                variables[-1] = (coordinate, int(value))
            else:
                raise SEMError("invalid derivative coordinate or order")
        self.limits.check_order(sum(order for _, order in variables))
        return sp.Derivative(args[0], *variables, evaluate=False)
