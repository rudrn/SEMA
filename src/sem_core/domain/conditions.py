"""Keep domain restrictions before symbolic cancellation."""

import logging

import sympy as sp

from . import Conditions

logger = logging.getLogger("sem_core")


def unique_conditions(*groups: Conditions) -> Conditions:
    result = tuple(dict.fromkeys(condition for group in groups for condition in group
                                 if condition != sp.S.true))
    if result:
        logger.debug("Applicable when %s", result)
    return result


def denominator_conditions(expression: sp.Basic) -> Conditions:
    factors = []
    for node in sp.preorder_traversal(expression):
        if isinstance(node, sp.Pow) and node.exp.is_negative:
            factors.append(sp.Ne(node.base, 0))
    return unique_conditions(tuple(factors))


def radical_conditions(expression: sp.Basic) -> Conditions:
    return unique_conditions(tuple(sp.Ge(node.base, 0) for node in sp.preorder_traversal(expression)
                                   if isinstance(node, sp.Pow) and node.exp.is_Rational
                                   and node.exp.q % 2 == 0))


def specialize_conditions(conditions: Conditions, values) -> Conditions:
    return unique_conditions(tuple(condition.subs(values, simultaneous=True) for condition in conditions))


def conflicts(conditions: Conditions) -> bool:
    if sp.S.false in conditions or any(sp.Not(condition) in conditions for condition in conditions):
        return True
    intervals = {}
    for condition in conditions:
        if not getattr(condition, "is_Relational", False) or len(condition.free_symbols) != 1:
            continue
        symbol, = condition.free_symbols
        difference = condition.lhs-condition.rhs
        if not difference.is_polynomial(symbol) or sp.degree(difference, symbol) > 2:
            continue
        try:
            allowed = condition.as_set()
        except (NotImplementedError, ValueError):
            continue
        intervals[symbol] = sp.Intersection(intervals.get(symbol, sp.S.Reals), allowed)
        if intervals[symbol].is_empty is True:
            return True
    return False


def canonical_conditions(conditions: Conditions) -> Conditions:
    result = []
    for condition in conditions:
        if isinstance(condition, (sp.Unequality, sp.Equality)) and condition.rhs == 0:
            lhs = sp.factor(condition.lhs)
            if isinstance(condition, sp.Unequality):
                for term in sp.Mul.make_args(lhs):
                    base = term.base if isinstance(term, sp.Pow) and term.exp.is_Integer else term
                    result.append(sp.Ne(base, 0))
            else:
                _constant, lhs = lhs.as_coeff_Mul()
                result.append(sp.Eq(lhs, 0) if lhs != 1 else condition)
        else:
            result.append(condition)
    return unique_conditions(tuple(result))
