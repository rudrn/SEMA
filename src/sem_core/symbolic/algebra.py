"""Derivations in the auxiliary differential algebra."""

from __future__ import annotations

import sympy as sp

from sem_core.domain import AuxiliarySpec, Limits, NormalForm, SEMError
from sem_core.domain.conditions import denominator_conditions, unique_conditions


def _remainder(expression: sp.Expr, auxiliary: AuxiliarySpec) -> sp.Expr:
    v = auxiliary.v
    law = sp.Poly(auxiliary.differential_law, v, domain="EX")
    return sp.Poly(expression, v, domain="EX").rem(law).as_expr().expand()


def normal_form(expression, auxiliary: AuxiliarySpec, *, velocity=None,
                limits: Limits = Limits()) -> NormalForm:
    expression = sp.sympify(expression)
    limits.check_expression(expression)
    if expression.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return NormalForm(sp.S.NaN, sp.S.NaN, sp.S.Zero, (sp.S.false,))
    conditions = denominator_conditions(expression)
    v = auxiliary.v
    if velocity is not None or not auxiliary.squared:
        expression = expression.subs(v, auxiliary.polynomial if velocity is None else velocity)
        conditions = unique_conditions(tuple(item.subs(v, auxiliary.polynomial if velocity is None
                                                      else velocity) for item in conditions),
                                       denominator_conditions(expression))
    numerator, denominator = sp.together(expression).as_numer_denom()
    if auxiliary.squared and velocity is None and (numerator.has(v) or denominator.has(v)):
        numerator = _remainder(numerator, auxiliary)
        denominator = _remainder(denominator, auxiliary)
        if denominator.has(v):
            # Localize at both the denominator and its conjugate. A fixed
            # square branch is handled before this step to avoid zero divisors.
            conjugate = denominator.subs(v, -v)
            conditions = unique_conditions(conditions, (sp.Ne(conjugate, 0),))
            numerator = _remainder(numerator * conjugate, auxiliary)
            denominator = _remainder(denominator * conjugate, auxiliary)
    conditions = unique_conditions(conditions, (sp.Ne(denominator, 0),))
    if denominator == 0:
        return NormalForm(sp.S.NaN, sp.S.NaN, sp.S.Zero, conditions)
    value = sp.cancel(numerator / denominator)
    limits.check_expression(value)
    numerator, denominator = value.as_numer_denom()
    return NormalForm(value, numerator, denominator, conditions)


class Derivation:
    def __init__(self, auxiliary: AuxiliarySpec, *, limits: Limits = Limits(),
                 stationary=None, velocity=None):
        self.auxiliary = auxiliary
        self.limits = limits
        self.stationary = stationary
        self.velocity = velocity
        self.cache: dict[sp.Expr, list[sp.Expr]] = {}
        self.conditions = ()

    def _reduce(self, expression):
        if self.stationary is not None:
            conditions = denominator_conditions(expression)
            values = {self.auxiliary.w: self.stationary, self.auxiliary.v: sp.S.Zero}
            self.conditions = unique_conditions(
                self.conditions, tuple(condition.subs(values, simultaneous=True) for condition in conditions))
            return expression.subs(values, simultaneous=True)
        result = normal_form(expression, self.auxiliary, velocity=self.velocity, limits=self.limits)
        self.conditions = unique_conditions(self.conditions, result.conditions)
        return result.expression

    def derivative(self, expression, order: int) -> sp.Expr:
        self.limits.check_order(order)
        expression = sp.sympify(expression)
        self.limits.check_expression(expression)
        if expression not in self.cache:
            self.cache[expression] = [self._reduce(expression)]
        derivatives = self.cache[expression]
        auxiliary = self.auxiliary
        while len(derivatives) <= order:
            value = derivatives[-1]
            result = sp.diff(value, auxiliary.z)
            if self.stationary is None:
                w, v, polynomial = auxiliary.w, auxiliary.v, auxiliary.polynomial
                velocity = self.velocity
                if velocity is None:
                    velocity = v if auxiliary.squared else polynomial
                result += velocity * sp.diff(value, w)
                if auxiliary.squared and self.velocity is None:
                    # The nonconstant branch extends v' = P'(w)/2 through smooth turning points.
                    result += polynomial.diff(w) * sp.diff(value, v) / 2
            derivatives.append(self._reduce(result))
        return derivatives[order]


def differentiate(expression, auxiliary: AuxiliarySpec, order: int = 1, *,
                  limits: Limits = Limits(), branch=None) -> sp.Expr:
    return Derivation(auxiliary, limits=limits,
                      stationary=branch.stationary if branch else None,
                      velocity=branch.velocity if branch else None).derivative(expression, order)
