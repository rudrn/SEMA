"""Parse a deliberately small exact arithmetic grammar."""

import ast
import re
from itertools import product

import sympy as sp

from .equation import Equation, InvalidEquation, conditions_unique

MAX_TEXT = 2048
MAX_ORDER = 8
MAX_DEGREE = 8
MAX_NODES = 128
MAX_DEPTH = 20
_COMPARISONS = {
    ast.Eq: sp.Eq,
    ast.NotEq: sp.Ne,
    ast.Lt: sp.Lt,
    ast.LtE: sp.Le,
    ast.Gt: sp.Gt,
    ast.GtE: sp.Ge,
}


def _tree(text: str) -> ast.expr:
    if not 0 < len(text) <= MAX_TEXT:
        raise InvalidEquation("expression length exceeds the grammar limit")
    if not re.fullmatch(r"[A-Za-z0-9_+*/()!<>= \t\r\n-]+", text):
        raise InvalidEquation("expression contains a character outside the grammar")
    try:
        root = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as error:
        raise InvalidEquation("invalid expression syntax") from error
    if sum(1 for _ in ast.walk(root)) > MAX_NODES:
        raise InvalidEquation("expression has too many nodes")
    return root


class Arithmetic:
    def __init__(
        self, parameters: dict[str, sp.Symbol], jets: dict[sp.Symbol, tuple[int, ...]]
    ) -> None:
        self.names = parameters | {symbol.name: symbol for symbol in jets}
        self.jets = set(jets)
        self.conditions: list[sp.Basic] = []

    def _require(self, condition: sp.Basic) -> None:
        if condition is sp.S.false:
            raise InvalidEquation("division by zero or a non-real power")
        if condition is not sp.S.true:
            self.conditions.append(condition)

    def expression(
        self, node: ast.expr, *, radicals: bool = False, depth: int = 0
    ) -> tuple[sp.Expr, int]:
        if depth > MAX_DEPTH:
            raise InvalidEquation("expression is nested too deeply")

        def child(operand: ast.expr) -> tuple[sp.Expr, int]:
            return self.expression(operand, radicals=radicals, depth=depth + 1)

        match node:
            case ast.Constant(value=value) if (
                type(value) is int and abs(value) <= 10**18
            ):
                return sp.Integer(value), 0
            case ast.Name(id=name) if name in self.names:
                symbol = self.names[name]
                return symbol, int(symbol in self.jets)
            case ast.UnaryOp(op=(ast.UAdd() | ast.USub()), operand=operand):
                value, degree = child(operand)
                return (-value if isinstance(node.op, ast.USub) else value), degree
            case ast.BinOp(left=left_node, op=op, right=right_node):
                left, left_degree = child(left_node)
                right, right_degree = child(right_node)
                match op:
                    case ast.Add():
                        result, degree = left + right, max(left_degree, right_degree)
                    case ast.Sub():
                        result, degree = left - right, max(left_degree, right_degree)
                    case ast.Mult():
                        result, degree = left * right, left_degree + right_degree
                    case ast.Div() if right_degree == 0:
                        self._require(sp.Ne(right, 0))
                        result, degree = left / right, left_degree
                    case ast.Pow() if (
                        right.is_Rational
                        and abs(right) <= MAX_DEGREE
                        and right.q <= 2
                        and (right.is_Integer or (radicals and left_degree == 0))
                        and (right >= 0 or left_degree == 0)
                    ):
                        if right.q == 2:
                            self._require(
                                sp.Gt(left, 0) if right < 0 else sp.Ge(left, 0)
                            )
                        elif right < 0:
                            self._require(sp.Ne(left, 0))
                        degree = left_degree * int(right) if left_degree else 0
                        if degree > MAX_DEGREE:
                            raise InvalidEquation(
                                "jet polynomial degree exceeds the limit"
                            )
                        result = left**right
                    case _:
                        raise InvalidEquation(
                            "unsupported operation, exponent, or jet denominator"
                        )
                if degree > MAX_DEGREE:
                    raise InvalidEquation("jet polynomial degree exceeds the limit")
                if any(
                    max(abs(int(n.p)).bit_length(), int(n.q).bit_length()) > 1024
                    for n in result.atoms(sp.Rational)
                ):
                    raise InvalidEquation("rational exceeds the expression size limit")
                return result, degree
            case _:
                raise InvalidEquation(
                    "undeclared symbol or unsupported expression syntax"
                )

    def assumption(self, text: str) -> sp.Basic:
        root = _tree(text)
        if (
            isinstance(root, ast.Compare)
            and len(root.ops) == 1
            and type(root.ops[0]) in _COMPARISONS
        ):
            left, _ = self.expression(root.left)
            right, _ = self.expression(root.comparators[0])
            return _COMPARISONS[type(root.ops[0])](left, right)
        raise InvalidEquation("assumptions must compare two parameter expressions")


def parse_scalars(
    values: dict[str, str], parameters: dict[str, sp.Symbol]
) -> tuple[dict[str, sp.Expr], tuple[sp.Basic, ...]]:
    arithmetic = Arithmetic(parameters, {})
    result = {
        name: arithmetic.expression(_tree(value), radicals=True)[0]
        for name, value in values.items()
    }
    return result, tuple(arithmetic.conditions)


def parse_equation(
    expression: str,
    dependent: str,
    independent: list[str],
    parameters: list[str],
    assumptions: list[str],
    wave: tuple[str, str] | None,
) -> Equation:
    symbols = {name: sp.Symbol(name, real=True) for name in parameters}
    coordinates = tuple(sp.Symbol(name, real=True) for name in independent)
    is_pde = len(coordinates) == 2
    jet_names = {dependent: (0, 0) if is_pde else (0,)}
    if not is_pde:
        jet_names.update({f"{dependent}{i}": (i,) for i in range(1, MAX_ORDER + 1)})
    else:
        for a, b in product(range(MAX_ORDER + 1), repeat=2):
            if 0 < a + b <= MAX_ORDER:
                jet_names[dependent + "x" * a + "t" * b] = (a, b)
                jet_names[dependent + "t" * b + "x" * a] = (a, b)
    if set(jet_names) & (set(symbols) | set(independent)):
        raise InvalidEquation("a parameter or coordinate collides with a jet name")
    canonical = {}
    for name, index in jet_names.items():
        canonical.setdefault(index, sp.Symbol(name, real=True))
    # Aliases are replaced only after grammar checks, so both spellings retain jet restrictions.
    jets = {sp.Symbol(name, real=True): index for name, index in jet_names.items()}
    arithmetic = Arithmetic(symbols, jets)
    residual, _ = arithmetic.expression(_tree(expression))
    residual = residual.xreplace(
        {symbol: canonical[index] for symbol, index in jets.items()}
    )
    parameter_arithmetic = Arithmetic(symbols, {})
    assumed = tuple(parameter_arithmetic.assumption(text) for text in assumptions)
    phase = None if is_pde else coordinates[0]
    if wave is not None:
        k, _ = parameter_arithmetic.expression(_tree(wave[0]), radicals=True)
        omega, _ = parameter_arithmetic.expression(_tree(wave[1]), radicals=True)
        phase = k * coordinates[0] + omega * coordinates[1]
    conditions = conditions_unique(
        assumed, tuple(arithmetic.conditions), tuple(parameter_arithmetic.conditions)
    )
    if sp.S.false in conditions:
        raise InvalidEquation("an assumption is identically false")
    used_jets = {
        symbol: index for index, symbol in canonical.items() if residual.has(symbol)
    }
    name = "z0"
    while name in set(independent) | set(symbols) | set(jet_names):
        name += "_"
    return Equation(
        residual,
        coordinates,
        used_jets,
        symbols,
        conditions,
        phase,
        sp.Symbol(name, real=True),
    )
