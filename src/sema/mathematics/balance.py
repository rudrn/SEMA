from dataclasses import dataclass
from itertools import combinations

import sympy as sp

from .conditions import contradicts, denominators
from .equation import Conditions, Equation, UnsupportedMath, conditions_unique
from .reduction import reduce

A = sp.Dummy("A", real=True, nonzero=True)
P = sp.Dummy("p", real=True, positive=True)
type Group = tuple[int, int]
type Terms = dict[Group, list[sp.Expr]]


@dataclass(frozen=True)
class Balance:
    pole_order: sp.Expr
    amplitude: sp.Expr | None
    leading: sp.Expr
    conditions: Conditions
    leading_power: sp.Expr


def _power(key: Group, order: sp.Expr) -> sp.Expr:
    degree, weight = key
    return -degree * order - weight


def _two_nonzero(terms: list[sp.Expr]) -> sp.Basic:
    return sp.Or(*(sp.And(sp.Ne(a, 0), sp.Ne(b, 0)) for a, b in combinations(terms, 2)))


def _at_order(order: sp.Expr, groups: Terms, conditions: Conditions) -> list[Balance]:
    by_power = {}
    for key, expressions in groups.items():
        degree, _ = key
        by_power.setdefault(_power(key, order), []).extend(
            value.subs(P, order) * A**degree for value in expressions
        )
    results = []
    earlier = conditions
    for power, terms in sorted(by_power.items()):
        leading = sp.factor(sum(terms))
        if len(terms) > 1:
            active = _two_nonzero(terms)
            if active is not sp.S.false:
                try:
                    roots = sp.solveset(leading, A, domain=sp.S.Reals - {0})
                except (NotImplementedError, ValueError):
                    roots = None
                amplitudes = (
                    tuple(roots)
                    if isinstance(roots, sp.FiniteSet)
                    else (() if roots == sp.S.EmptySet else (None,))
                )
                for root in amplitudes:
                    branch = conditions_unique(earlier, (active,))
                    if root is None:
                        branch = conditions_unique(branch, (sp.Eq(leading, 0),))
                    else:
                        branch = conditions_unique(
                            tuple(item.subs(A, root) for item in branch),
                            (sp.Ne(root, 0), sp.Eq(sp.im(root), 0)),
                            denominators(root),
                        )
                    if not contradicts(branch):
                        results.append(Balance(order, root, leading, branch, power))
        # A more singular group may disappear on a special parameter fiber.
        earlier = conditions_unique(earlier, (sp.Eq(leading, 0),))
        if contradicts(earlier):
            break
    return results


def _symbolic_order(
    root: sp.Expr, key: Group, groups: Terms, conditions: Conditions
) -> Balance | None:
    terms = [value.subs(P, root) for value in groups[key]]
    leading = sp.factor(sum(terms))
    requirements = [
        sp.Gt(root, 0),
        sp.Eq(sp.im(root), 0),
        _two_nonzero(terms),
        sp.Eq(leading, 0),
    ]
    power = _power(key, root)
    for other, values in groups.items():
        if other != key:
            coefficient = sp.factor(sum(values).subs(P, root))
            requirements.append(
                sp.Or(sp.Gt(_power(other, root), power), sp.Eq(coefficient, 0))
            )
    branch = conditions_unique(conditions, tuple(requirements), denominators(root))
    if contradicts(branch):
        return None
    return Balance(root, None, leading * A ** key[0], branch, power)


def dominant_balances(equation: Equation) -> list[Balance]:
    residual, jets = reduce(equation)
    monomials = sp.Poly(residual, *jets).terms()
    if len(monomials) > 64:
        raise UnsupportedMath("too many monomials for dominant-balance analysis")
    groups: Terms = {}
    for powers, coefficient in monomials:
        if coefficient == 0:
            continue
        degree, weight = sum(powers), sum(i * n for i, n in enumerate(powers))
        leading = coefficient * sp.prod(
            sp.FallingFactorial(-P, i) ** n for i, n in enumerate(powers)
        )
        groups.setdefault((degree, weight), []).append(leading)
    orders = {
        sp.Rational(v - w, d - e)
        for (d, w), (e, v) in combinations(groups, 2)
        if d != e
    }
    symbolic = []
    for key, terms in groups.items():
        if len(terms) < 2:
            continue
        polynomial = sp.Poly(sum(terms), P)
        conditions = equation.conditions
        if polynomial.is_zero or polynomial.as_expr().free_symbols - {P}:
            degeneracy = tuple(sp.Eq(value, 0) for value in polynomial.all_coeffs())
            branch = _symbolic_order(
                P, key, groups, conditions_unique(conditions, degeneracy)
            )
            if branch is not None:
                symbolic.append(branch)
        if polynomial.degree() > 0:
            try:
                roots = sp.solve(polynomial.as_expr(), P)
            except (NotImplementedError, ValueError):
                roots = []
            for root in roots:
                if root.is_number and root.is_positive:
                    orders.add(root)
                elif not root.is_number:
                    branch = _symbolic_order(root, key, groups, conditions)
                    if branch is not None:
                        symbolic.append(branch)
    return [
        item
        for order in sorted(
            (value for value in orders if value.is_positive), key=sp.default_sort_key
        )
        for item in _at_order(order, groups, equation.conditions)
    ] + symbolic
