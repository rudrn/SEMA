from dataclasses import dataclass
from typing import Literal

import sympy as sp

from .conditions import contradicts, denominators, real_witness, zero_under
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
    coefficient_sums: tuple[tuple[sp.Expr, tuple[sp.Expr, ...], sp.Expr], ...] = ()
    reduced_residual: sp.Expr | None = None
    witness: Conditions = ()
    omitted_substitutions: int = 0
    original_residual: sp.Expr | None = None


def _coefficient_sums(
    residual: sp.Expr | None, auxiliary: AuxiliaryEquation
) -> tuple[tuple[sp.Expr, tuple[sp.Expr, ...], sp.Expr], ...]:
    if (
        residual is None
        or not residual.is_Add
        or not residual.is_polynomial(*auxiliary.variables)
    ):
        return ()
    contributions: dict[sp.Expr, list[sp.Expr]] = {}
    for term in sp.Add.make_args(residual):
        for monomial, value in auxiliary.coefficient_terms(term):
            if value != 0:
                contributions.setdefault(monomial, []).append(value)
    return tuple(
        (monomial, tuple(values), sp.cancel(sp.Add(*values)))
        for monomial, values in sorted(
            contributions.items(),
            key=lambda item: sp.default_sort_key(item[0]),
            reverse=True,
        )
    )


def verify(
    equation: Equation,
    polynomial: sp.Expr,
    auxiliary: AuxiliaryEquation,
    values: dict[sp.Symbol, sp.Expr],
    conditions: Conditions = (),
    *,
    nonconstant: bool = False,
) -> Verification:
    phase = equation.profile_phase().subs(values, simultaneous=True)
    profile = polynomial.subs(values, simultaneous=True)
    # The only coordinate-dependent denominator permitted in the ansatz is Q.
    # Its exclusion is recorded on the realized profile, outside parameter conditions.
    conditions = conditions_unique(
        specialize(equation.conditions, values),
        specialize(conditions, values),
        denominators(phase),
        tuple(item for item in denominators(profile) if not item.has(Q)),
    )
    derivatives = [profile]
    order = max((sum(index) for index in equation.jets.values()), default=0)
    for _ in range(max(order, int(nonconstant))):
        derivatives.append(auxiliary.derivative(derivatives[-1]))
        bounded(derivatives[-1])
    if nonconstant:
        derivative = derivatives[1]
        conditions = conditions_unique(
            conditions,
            (
                sp.Or(
                    *(
                        sp.Ne(coefficient, 0)
                        for _, coefficient in auxiliary.coefficient_terms(derivative)
                    )
                ),
            ),
        )
    if contradicts(conditions):
        return Verification(
            "rejected", sp.S.Zero, conditions, "incompatible or undefined branch"
        )
    replacements = {}
    for jet, index in equation.jets.items():
        scale = sp.prod(
            phase.diff(coordinate) ** count
            for coordinate, count in zip(equation.coordinates, index, strict=True)
        )
        replacements[jet] = derivatives[sum(index)] * scale
    original = equation.expression.subs(values, simultaneous=True)
    residual = original.xreplace(replacements)
    bounded(residual)
    original_residual = residual
    substituted_residual = residual if sp.count_ops(residual) <= 100 else None
    conditions = conditions_unique(
        conditions, tuple(item for item in denominators(residual) if not item.has(Q))
    )
    residual = auxiliary.normal_form(residual)
    if contradicts(conditions) or residual.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return Verification(
            "rejected", residual, conditions, "incompatible or undefined branch"
        )
    if not zero_under(residual, conditions):
        if any(
            value.is_zero is False for _, value in auxiliary.coefficient_terms(residual)
        ):
            return Verification(
                "rejected",
                residual,
                conditions,
                "nonzero original residual",
                original_residual=original_residual,
            )
        return Verification(
            "inconclusive",
            residual,
            conditions,
            "original residual not proved zero",
            original_residual=original_residual,
        )
    point = real_witness(conditions)
    if point is None:
        return Verification(
            "inconclusive",
            residual,
            conditions,
            "branch conditions lack a real witness",
            original_residual=original_residual,
        )
    substitutions = tuple(
        (index, sp.expand(replacements[jet]))
        for jet, index in sorted(
            equation.jets.items(), key=lambda item: (sum(item[1]), item[1])
        )
        if any(index) and sp.count_ops(replacements[jet]) <= 60
    )[:12]
    return Verification(
        "verified",
        sp.S.Zero,
        conditions,
        "original residual vanishes by the logistic identity"
        if auxiliary.id == "logistic"
        else "original residual vanishes under the auxiliary relation",
        substituted_residual,
        substitutions,
        _coefficient_sums(substituted_residual, auxiliary),
        residual if sp.count_ops(residual) <= 100 else None,
        tuple(sp.Eq(symbol, value, evaluate=False) for symbol, value in point.items()),
        sum(bool(any(index)) for index in equation.jets.values()) - len(substitutions),
        original_residual,
    )
