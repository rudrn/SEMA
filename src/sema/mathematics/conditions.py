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


def _numerator_factors(expression: sp.Expr) -> set[sp.Expr]:
    numerator = sp.factor(sp.together(expression).as_numer_denom()[0])
    bases = {
        factor.base
        if isinstance(factor, sp.Pow)
        and factor.exp.is_Integer
        and factor.exp.is_positive
        else factor
        for factor in sp.Mul.make_args(numerator)
    }
    return {
        -base if base.could_extract_minus_sign() else base
        for base in bases
        if base.is_zero is not False
    }


def contradicts(conditions: Conditions) -> bool:
    if sp.S.false in conditions or any(
        sp.Not(item) in conditions for item in conditions
    ):
        return True
    equalities = [item for item in conditions if isinstance(item, sp.Equality)]
    if not equalities:
        return False
    required_nonzero = set().union(
        *(
            _numerator_factors(item.lhs - item.rhs)
            for item in conditions
            if isinstance(
                item, (sp.Unequality, sp.StrictGreaterThan, sp.StrictLessThan)
            )
        )
    )
    return any(
        _numerator_factors(item.lhs - item.rhs) <= required_nonzero
        for item in equalities
    )


def _is_witness_value(symbol: sp.Symbol, value: sp.Expr) -> bool:
    if value.is_real is not True or value.is_finite is not True:
        return False
    return all(
        getattr(value, property_name) is expected
        for property_name in ("is_positive", "is_negative", "is_zero")
        if (expected := getattr(symbol, property_name)) is not None
    )


def real_witness(conditions: Conditions) -> dict[sp.Symbol, sp.Expr] | None:
    """Prove consistency by a concrete exact real specialization."""
    if not conditions:
        return {}
    if contradicts(conditions):
        return None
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
        left, right = real_witness(tuple(related)), real_witness(tuple(remaining))
        return left | right if left is not None and right is not None else None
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
                _is_witness_value(symbol, value) for symbol, value in values.items()
            ):
                if not specialize(conditions, values):
                    return values
    return None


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
