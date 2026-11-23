"""Power-law dominant balances for autonomous scalar ODEs."""

from itertools import combinations

import sympy as sp

from sem_core.domain import BalanceResult, Limits, OrderSelection, UnsupportedError
from sem_core.domain.conditions import canonical_conditions, conflicts, denominator_conditions, unique_conditions
from .reduction import jet_form


def _balance_at(exponent, terms, p, amplitude, given):
    powers = {}
    for degree, weight, factor in terms:
        value = sp.factor(factor.subs(p, exponent))
        if value != 0:
            powers.setdefault(degree*exponent-weight, []).append((degree, value))
    results = []
    vanished = given
    for lowest, group in sorted(powers.items()):
        coefficients = tuple(coefficient for _, coefficient in group)
        grouped = {}
        for degree, coefficient in group:
            grouped[degree] = grouped.get(degree, 0)+coefficient
        if len(group) > 1:
            leading = sp.expand(sum(value*amplitude**degree for degree, value in group))
            conditions = canonical_conditions(unique_conditions(vanished, (_two_nonzero(coefficients),)))
            if not conflicts(conditions):
                if leading == 0:
                    results.append(BalanceResult(exponent, (amplitude,), leading, conditions))
                else:
                    solutions = sp.solveset(leading, amplitude, domain=sp.S.Complexes)
                    if isinstance(solutions, sp.FiniteSet):
                        for value in solutions:
                            branch = canonical_conditions(unique_conditions(
                                conditions, (sp.Ne(value, 0),), denominator_conditions(value)))
                            if not conflicts(branch) and not value.has(sp.nan, sp.zoo):
                                results.append(BalanceResult(exponent, (value,), leading, branch))
                    elif solutions != sp.S.EmptySet:
                        results.append(BalanceResult(exponent, (), leading, conditions,
                                                     (f"amplitudes unresolved at power {lowest}",)))
        vanished = canonical_conditions(unique_conditions(
            vanished, tuple(sp.Eq(sp.factor(value), 0) for value in grouped.values())))
        if conflicts(vanished):
            break
    return results


def _two_nonzero(coefficients):
    return sp.Or(*(sp.And(sp.Ne(left, 0), sp.Ne(right, 0))
                   for left, right in combinations(coefficients, 2)))


def _symbolic_balance(exponent, key, grouped, p, amplitude, given):
    degree, weight = key
    power = degree*exponent-weight
    values = tuple(sp.factor(value.subs(p, exponent)) for value in grouped[key])
    conditions = [sp.Eq(sp.expand(sum(values)), 0), _two_nonzero(values)]
    for (other_degree, other_weight), factors in grouped.items():
        if (other_degree, other_weight) == key:
            continue
        other_power = other_degree*exponent-other_weight
        coefficient = sp.factor(sum(factors).subs(p, exponent))
        conditions.append(sp.Or(sp.Lt(power, other_power), sp.Eq(coefficient, 0)))
    conditions = canonical_conditions(unique_conditions(given, tuple(conditions), denominator_conditions(exponent)))
    if conflicts(conditions):
        return None
    return BalanceResult(exponent, (amplitude,), sum(values)*amplitude**degree, conditions)


def dominant_balance(equation, *, limits=Limits()):
    if equation.kind != "ode":
        raise UnsupportedError("dominant balance requires an ODE")
    z = equation.independent[0]
    limits.check_expression(equation.expression)
    expression, jets, _ = jet_form(equation.expression, equation.dependent, z, limits)
    if expression.has(z):
        raise UnsupportedError("dominant balance requires an autonomous equation")
    try:
        monomials = sp.Poly(expression, *jets).terms()
    except sp.PolynomialError as exc:
        raise UnsupportedError("dominant balance requires a polynomial in the jets") from exc
    p, amplitude = sp.Dummy("p", real=True), sp.Dummy("A", nonzero=True)
    given = canonical_conditions(unique_conditions(equation.constraints, equation.assumptions))
    grouped = {}
    terms = []
    for degrees, coefficient in monomials:
        if coefficient == 0:
            continue
        degree = sum(degrees)
        weight = sum(index*power for index, power in enumerate(degrees))
        factor = coefficient*sp.prod(sp.FallingFactorial(p, index)**power for index, power in enumerate(degrees))
        grouped.setdefault((degree, weight), []).append(factor)
        terms.append((degree, weight, factor))
    exponents = {
        sp.Rational(j-k, d-e)
        for (d, j), (e, k) in combinations(grouped, 2) if d != e
    }
    symbolic = []
    for key, factors in grouped.items():
        if len(factors) < 2:
            continue
        polynomial = sp.Poly(sum(factors), p)
        if polynomial.is_zero:
            roots = (p,)
        else:
            roots = sp.solve(polynomial.as_expr(), p)
            if polynomial.as_expr().free_symbols - {p}:
                # A parameter specialization can make the polynomial
                # identically zero, leaving an entire range of exponents.
                identity = tuple(sp.Eq(coefficient, 0) for coefficient in polynomial.all_coeffs())
                exceptional = _symbolic_balance(p, key, grouped, p, amplitude,
                                                unique_conditions(given, identity))
                if exceptional is not None:
                    symbolic.append(exceptional)
        for root in roots:
            if root.is_number and root.is_real:
                exponents.add(root)
            elif root.is_real is not False:
                result = _symbolic_balance(root, key, grouped, p, amplitude, given)
                if result is not None:
                    symbolic.append(result)
    return [item for exponent in sorted(exponents) for item in _balance_at(exponent, terms, p, amplitude, given)
            if item not in symbolic] + symbolic


def select_ansatz_order(balances, auxiliary, *, pole_budget=False):
    """Return the smallest matching order, or explain why a finite search is needed."""
    orders = []
    for result in balances:
        if result.exponent.is_negative is not True or not result.amplitudes:
            continue
        poles = (sp.S.One,) if pole_budget else auxiliary.singularity_orders()
        orders.extend(-result.exponent/pole for pole in poles)
    integers = sorted(order for order in orders if order.is_Integer and order > 0)
    if integers:
        diagnostic = ("multiple balances have integer orders",) if len(set(integers)) > 1 else ()
        return OrderSelection(int(integers[0]), diagnostic)
    reason = "fractional ansatz degree" if orders else "no compatible pole balance"
    return OrderSelection(None, (reason, "choose an explicit finite range of integer ansatz orders"))
