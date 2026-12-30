from itertools import combinations, islice, product

import sympy as sp

from .equation import Conditions, conditions_unique, specialize


def normalize_constraints(conditions: Conditions) -> Conditions:
    """Normalize guarded nonzero conditions and propagate explicit equalities."""
    fixed = {
        item.lhs: item.rhs
        for item in conditions
        if isinstance(item, sp.Equality) and item.lhs.is_Symbol and item.rhs.is_number
    }
    signs = {
        item.lhs: sp.Dummy(
            real=True,
            **({"positive": True} if item.rel_op == ">" else {"negative": True}),
        )
        for item in conditions
        if isinstance(item, (sp.StrictGreaterThan, sp.StrictLessThan))
        and item.lhs.is_Symbol
        and item.rhs == 0
    }

    def normalize(item: sp.Basic) -> sp.Basic:
        if item.func in (sp.And, sp.Or):
            return item.func(*(normalize(arg) for arg in item.args))
        if not isinstance(item, sp.Unequality):
            return item
        expression = item.lhs - item.rhs
        numerator, denominator = expression.as_numer_denom()
        if denominator != 1:
            return item
        _, base = numerator.as_coeff_Mul()
        while base.is_Pow and base.exp.is_Integer and base.exp.is_positive:
            base = base.base
        probe = base.xreplace(signs)
        if probe.is_zero is False:
            return sp.S.true
        if base.is_zero is True:
            return sp.S.false
        return sp.Ne(base, 0).canonical

    guards = tuple(
        guard
        for item in conditions
        if item.is_Relational
        for expression in (item.lhs, item.rhs)
        for guard in denominators(expression)
    )
    return conditions_unique(
        tuple(sp.Eq(symbol, value) for symbol, value in fixed.items()),
        tuple(normalize(item.xreplace(fixed)) for item in (*guards, *conditions)),
    )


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


def _satisfies(conditions: Conditions, values: dict[sp.Symbol, sp.Expr]) -> bool:
    try:
        return not specialize(conditions, values)
    except TypeError:
        # A trial point can be outside a radical or rational expression's real
        # domain. It says nothing about the remaining points or the family.
        return False


def _fixed_rationals(conditions: Conditions) -> dict[sp.Symbol, sp.Expr]:
    """Extract only unconditional one-symbol equalities with rational pivots."""
    fixed = {}
    for item in conditions:
        if not isinstance(item, sp.Equality):
            continue
        constant, term = (item.lhs - item.rhs).as_coeff_Add()
        coefficient, symbol = term.as_coeff_Mul()
        if (
            symbol.is_Symbol
            and constant.is_Rational
            and coefficient.is_Rational
            and coefficient != 0
        ):
            fixed[symbol] = -constant / coefficient
    return fixed


def real_witness(conditions: Conditions) -> dict[sp.Symbol, sp.Expr] | None:
    """Prove consistency by a concrete exact real specialization."""
    if not conditions:
        return {}
    if contradicts(conditions):
        return None
    fixed = _fixed_rationals(conditions)
    if fixed:
        if not all(_is_witness_value(k, v) for k, v in fixed.items()):
            return None
        try:
            reduced = specialize(conditions, fixed)
        except TypeError:
            return None
        rest = real_witness(reduced)
        if rest is None or not _satisfies(conditions, fixed | rest):
            return None
        return fixed | rest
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
    small = (
        sp.S.Zero,
        sp.S.One,
        sp.S.NegativeOne,
        sp.Rational(1, 2),
        sp.Integer(2),
        sp.Integer(-2),
    )
    # A valid exact sample is sufficient for existence. Try it before asking
    # SymPy for symbolic boundaries, especially for radical IVP conditions.
    for points in islice(product(small, repeat=len(symbols)), 96):
        values = dict(zip(symbols, points, strict=True))
        if all(
            _is_witness_value(symbol, value) for symbol, value in values.items()
        ) and _satisfies(conditions, values):
            return values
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
            values = list(small)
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
                if _satisfies(conditions, values):
                    return values
    return None


def zero_under(expression: sp.Expr, conditions: Conditions) -> bool:
    numerator = sp.factor(sp.cancel(expression).as_numer_denom()[0])
    if numerator == 0:
        return True
    # A non-polynomial reality guard can prevent Groebner construction.
    # Prove cancellation with a sufficient subset of exact equalities first.
    fixed = _fixed_rationals(conditions)
    if fixed:
        try:
            restricted = expression.xreplace(fixed)
        except (ValueError, TypeError):
            return False
        if restricted.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return False
        if sp.cancel(restricted) == 0:
            return True
    if numerator.has(sp.CRootOf):
        try:
            symbols = sorted(numerator.free_symbols, key=sp.default_sort_key)
            if symbols:
                if sp.Poly(numerator, *symbols, extension=True).is_zero:
                    return True
            elif not any(sp.to_number_field(numerator).coeffs()):
                return True
        except (sp.PolynomialError, ValueError, NotImplementedError):
            pass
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
