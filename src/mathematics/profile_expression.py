"""Compile a validated finite profile tree inside the isolated CAS process."""

from dataclasses import dataclass

import sympy as sp

from .equation import Conditions, UnsupportedMath
from .simplest_equations import AuxiliaryEquation, Q, V


@dataclass(frozen=True)
class ProfileExpression:
    profile: sp.Expr
    coefficients: tuple[sp.Symbol, ...]
    divisors: tuple[sp.Expr, ...]
    conditions: Conditions
    weight: int


def compile_profile(
    tree: dict | str | int, law: AuxiliaryEquation
) -> ProfileExpression:
    symbols: dict[str, sp.Symbol] = {}
    divisors: list[sp.Expr] = []
    guards: list[sp.Basic] = []

    def build(node: dict | str | int) -> sp.Expr:
        if node == "Q":
            return Q
        if isinstance(node, str):
            if node not in symbols:
                symbols[node] = sp.Dummy(node, real=True)
            return symbols[node]
        if type(node) is int:
            return sp.Integer(node)
        match node["operation"]:
            case "add":
                value = sp.Add(*(build(item) for item in node["arguments"]))
            case "multiply":
                value = sp.Mul(*(build(item) for item in node["arguments"]))
            case "power":
                value = build(node["argument"]) ** node["exponent"]
            case "derivative":
                value = law.derivative(build(node["argument"]))
            case "divide":
                top = build(node["numerator"])
                bottom = build(node["denominator"])
                divisor = bottom.as_numer_denom()[0]
                if divisor.has(V):
                    raise UnsupportedMath(
                        "division by a velocity-dependent expression is unsupported"
                    )
                if divisor.is_zero is True:
                    raise UnsupportedMath("identically zero divisor")
                # The polynomial must not vanish identically on a parameter branch.
                nonzero = sp.Or(
                    *(sp.Ne(c, 0) for c in sp.Poly(divisor, Q).all_coeffs())
                )
                if nonzero is not sp.true:
                    guards.append(nonzero)
                if divisor.has(Q):
                    divisors.append(divisor)
                value = top / bottom
            case _:
                raise UnsupportedMath("unknown profile operation")
        if sp.count_ops(value) > 512:
            raise UnsupportedMath("intermediate profile too large")
        reduced = law.normal_form(value)
        if sp.count_ops(reduced) > 512:
            raise UnsupportedMath("reduced profile too large")
        return reduced

    profile = build(tree)
    if not profile.has(Q, V):
        raise UnsupportedMath("profile expression reduces to a constant")
    # Nominal weight at infinity and degree bound for finite denominator zeros.
    num, den = profile.as_numer_denom()
    d = int(sp.degree(den, Q))
    n = max(
        i * law.pole_order + j * law.velocity_weight
        for i, j in sp.Poly(num, Q, V).monoms()
    )
    weight = max(d, n - d * law.pole_order)
    return ProfileExpression(
        profile,
        tuple(symbols[k] for k in sorted(symbols)),
        tuple(dict.fromkeys(divisors)),
        tuple(guards),
        weight,
    )
