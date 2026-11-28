from dataclasses import dataclass
from typing import Literal

import sympy as sp

from .conditions import contradicts, denominators, has_witness, zero_under
from .equation import Conditions, Equation, MultiIndex, conditions_unique, specialize
from .reduction import bounded
from .simplest_equations import AuxiliaryEquation, Q


@dataclass(frozen=True)
class Verification:
    status: Literal["verified", "rejected", "inconclusive"]
    residual: sp.Expr
    conditions: Conditions
    reason: str
    substituted_residual: sp.Expr | None = None
    substitutions: tuple[tuple[MultiIndex, sp.Expr], ...] = ()
    coefficient_sums: tuple[tuple[int, tuple[sp.Expr, ...], sp.Expr], ...] = ()


def _coefficient_sums(
    residual: sp.Expr | None,
) -> tuple[tuple[int, tuple[sp.Expr, ...], sp.Expr], ...]:
    if residual is None or not residual.is_Add:
        return ()
    contributions: dict[int, list[sp.Expr]] = {}
    try:
        for term in sp.Add.make_args(residual):
            for (power,), value in sp.Poly(term, Q).terms():
                if value != 0:
                    contributions.setdefault(power, []).append(value)
    except sp.PolynomialError:
        return ()
    return tuple(
        (power, tuple(values), sp.cancel(sp.Add(*values)))
        for power, values in sorted(contributions.items(), reverse=True)
    )[:12]


def verify(
    equation: Equation,
    polynomial: sp.Expr,
    auxiliary: AuxiliaryEquation,
    values: dict[sp.Symbol, sp.Expr],
    conditions: Conditions = (),
) -> Verification:
    phase = equation.phase.subs(values, simultaneous=True)
    profile = polynomial.subs(values, simultaneous=True)
    conditions = conditions_unique(
        specialize(equation.conditions, values),
        specialize(conditions, values),
        denominators(phase),
        denominators(profile),
    )
    # The displayed profile is the composition F(Q(phase)). Differentiate it
    # using Q' and the derivatives of the restored phase in each original coordinate.
    replacements = {}
    for jet, index in equation.jets.items():
        derivative = profile
        for coordinate, count in zip(equation.coordinates, index, strict=True):
            for _ in range(count):
                derivative = phase.diff(coordinate) * auxiliary.derivative(derivative)
                bounded(derivative)
        replacements[jet] = derivative
    original = equation.expression.subs(values, simultaneous=True)
    residual = original.xreplace(replacements)
    bounded(residual)
    substituted_residual = residual if sp.count_ops(residual) <= 100 else None
    conditions = conditions_unique(conditions, denominators(residual))
    residual = sp.cancel(residual)
    if contradicts(conditions) or residual.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return Verification(
            "rejected", residual, conditions, "incompatible or undefined branch"
        )
    if not zero_under(residual, conditions):
        coefficients = sp.Poly(residual.as_numer_denom()[0], Q).coeffs()
        if any(item.is_zero is False for item in coefficients):
            return Verification(
                "rejected", residual, conditions, "nonzero original residual"
            )
        return Verification(
            "inconclusive", residual, conditions, "original residual not proved zero"
        )
    if not has_witness(conditions):
        return Verification(
            "inconclusive",
            residual,
            conditions,
            "branch conditions lack a real witness",
        )
    return Verification(
        "verified",
        sp.S.Zero,
        conditions,
        "original residual vanishes by the logistic identity",
        substituted_residual,
        tuple(
            (index, sp.expand(replacements[jet]))
            for jet, index in sorted(
                equation.jets.items(), key=lambda item: (sum(item[1]), item[1])
            )
            if any(index) and sp.count_ops(replacements[jet]) <= 60
        )[:12],
        _coefficient_sums(substituted_residual),
    )
