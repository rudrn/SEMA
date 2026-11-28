from itertools import combinations, islice, product

import sympy as sp

from .equation import Conditions, conditions_unique, specialize


def denominators(expression: sp.Expr) -> Conditions:
    return conditions_unique(
        tuple(
            sp.Ne(node.base, 0)
            for node in sp.preorder_traversal(expression)
            if isinstance(node, sp.Pow) and node.exp.is_negative is True
        )
    )


def contradicts(conditions: Conditions) -> bool:
    if sp.S.false in conditions or any(
        sp.Not(item) in conditions for item in conditions
    ):
        return True
    for equality in (item for item in conditions if isinstance(item, sp.Equality)):
        difference = equality.lhs - equality.rhs
        for other in conditions:
            if isinstance(other, sp.Unequality):
                quotient = sp.cancel((other.lhs - other.rhs) / difference)
                if (
                    not quotient.free_symbols
                    and quotient.is_finite
                    and quotient.is_zero is False
                ):
                    return True
    return False


def has_witness(conditions: Conditions) -> bool:
    """Prove consistency by a concrete exact real specialization."""
    if not conditions:
        return True
    if contradicts(conditions):
        return False
    # Factor out independent conditions so a fixed coordinate cannot starve other searches.
    condition = conditions[0]
    related = [condition]
    names = set(condition.free_symbols)
    remaining = list(conditions[1:])
    while True:
        connected = [item for item in remaining if names & item.free_symbols]
        if not connected:
            break
        related.extend(connected)
        remaining = [item for item in remaining if item not in connected]
        names.update(*(item.free_symbols for item in connected))
    if remaining:
        return has_witness(tuple(related)) and has_witness(tuple(remaining))
    symbols = sorted(names, key=sp.default_sort_key)
    equalities = [
        item.lhs - item.rhs for item in conditions if isinstance(item, sp.Equality)
    ]
    try:
        roots = sp.solve(equalities, symbols, dict=True) if equalities else [{}]
    except (NotImplementedError, ValueError):
        roots = []
    for root in [{}] + roots[:16]:
        free = [symbol for symbol in symbols if symbol not in root]
        choices = []
        for symbol in free:
            values = [
                sp.S.Zero,
                sp.S.One,
                sp.S.NegativeOne,
                sp.Rational(1, 2),
                sp.Integer(2),
                sp.Integer(-2),
            ]
            for item in conditions:
                if item.is_Relational and item.free_symbols == {symbol}:
                    try:
                        for point in sp.solve(item.lhs - item.rhs, symbol)[:8]:
                            if point.is_real is True:
                                values.extend((point, point + 1, point - 1))
                    except (NotImplementedError, ValueError):
                        continue
            values = list(dict.fromkeys(values))
            values.extend(
                (left + right) / 2 for left, right in combinations(values[:24], 2)
            )
            choices.append(list(dict.fromkeys(values)))
        for points in islice(product(*choices), 96):
            values = dict(zip(free, points))
            values.update(
                {
                    key: value.subs(values, simultaneous=True)
                    for key, value in root.items()
                }
            )
            if all(
                value.is_real is True and value.is_finite is True
                for value in values.values()
            ):
                if not specialize(conditions, values):
                    return True
    return False


def zero_under(expression: sp.Expr, conditions: Conditions) -> bool:
    numerator = sp.factor(sp.cancel(expression).as_numer_denom()[0])
    if numerator == 0:
        return True
    equalities = [
        sp.cancel(item.lhs - item.rhs).as_numer_denom()[0]
        for item in conditions
        if isinstance(item, sp.Equality)
    ]
    symbols = sorted(
        numerator.free_symbols.union(*(item.free_symbols for item in equalities)),
        key=sp.default_sort_key,
    )
    if equalities and symbols:
        try:
            return (
                sp.groebner(equalities, *symbols, extension=True).reduce(numerator)[1]
                == 0
            )
        except (sp.PolynomialError, ValueError, NotImplementedError):
            return False
    return False
