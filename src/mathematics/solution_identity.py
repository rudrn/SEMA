"""Conservative comparison of verified profiles within a search."""

import sympy as sp

from .conditions import zero_under
from .equation import Conditions
from .simplest_equations.elliptic import JacobiSN, JacobiSNPrime


def _rational_form(expression: sp.Expr) -> sp.Expr:
    return sp.cancel(expression) if sp.count_ops(expression) <= 32 else expression


def _nonzero_base(expression: sp.Expr) -> sp.Expr:
    _, base = expression.as_coeff_Mul()
    if base.is_Pow and base.exp.is_Integer and base.exp.is_positive:
        return _nonzero_base(base.base)
    return base


def _exclusion_base(expression: sp.Expr) -> sp.Expr:
    base = _nonzero_base(expression)
    return -base if base.could_extract_minus_sign() else base


def _condition(condition: sp.Basic, signs: dict[sp.Symbol, sp.Symbol]) -> sp.Basic:
    if condition.func is sp.Or:
        return sp.Or(*(_condition(item, signs) for item in condition.args))
    if isinstance(condition, sp.Unequality):
        base = _nonzero_base(condition.lhs - condition.rhs)
        # Use sign assumptions only to remove a condition already implied.
        if sp.Ne(base.xreplace(signs), 0) is sp.S.true:
            return sp.S.true
        return sp.Ne(base, 0).canonical if base.is_zero is not True else sp.S.false
    return condition


def solution_identity(
    candidate: dict, phase_probe: sp.Symbol, phase: sp.Expr, auxiliary: str
) -> dict:
    conditions = candidate["verification"]["conditions"]
    fixed = {
        item.lhs: item.rhs
        for item in conditions
        if isinstance(item, sp.Equality) and item.lhs.is_Symbol and item.rhs.is_Rational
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
    normalized_conditions = {
        _condition(item.xreplace(fixed), signs) for item in conditions
    } - {sp.S.true}
    normalized_conditions.update(
        sp.Eq(symbol, value) for symbol, value in fixed.items()
    )
    # For polynomial factors the nonzero product and its individual guards
    # are equivalent over the reals. Leave rational and partial functions intact.
    split = set()
    for guard in normalized_conditions:
        if isinstance(guard, sp.Unequality):
            expr = guard.lhs - guard.rhs
            if expr.is_Mul and expr.is_polynomial():
                split.update(_condition(sp.Ne(term, 0), signs) for term in expr.args)
                continue
        split.add(guard)
    normalized_conditions = split - {sp.S.true}
    profile = candidate["profile"].xreplace(fixed)
    if sp.count_ops(profile) <= 32 and profile.has(sp.exp, sp.tanh, sp.coth, sp.cosh):
        profile = sp.cancel(profile.rewrite(sp.exp))
    restored = {phase_probe: _rational_form(phase.xreplace(fixed))}
    exclusions = set()
    for expression in candidate["coordinate_exclusions"]:
        value = expression.xreplace(fixed)
        if value.func in (sp.tanh, sp.coth) and value.args[0].is_real is True:
            # On the real line tanh vanishes at zero and coth never vanishes
            # where it is defined. Its pole is a separate recorded exclusion.
            if value.func is sp.coth:
                continue
            value = value.args[0]
        value = _exclusion_base(value.xreplace(restored))
        if value.is_zero is not False:
            if value.is_Mul and value.is_polynomial():
                exclusions.update(
                    _exclusion_base(term)
                    for term in value.args
                    if term.is_zero is not False
                )
            else:
                exclusions.add(value)
    profile = profile.xreplace(restored)
    periodic = set().union(
        *(item.atoms(JacobiSN, JacobiSNPrime) for item in (profile, *exclusions))
    )
    if auxiliary == "jacobi" and periodic and not candidate["interval"]:
        # A half-period negates both sn and its derivative. It must also
        # preserve the set of excluded coordinates.
        reverse = {term: -term for term in periodic}
        if {
            _exclusion_base(item.xreplace(reverse)) for item in exclusions
        } == exclusions:
            profile = min((profile, profile.xreplace(reverse)), key=sp.default_sort_key)
    return {
        "profile": profile,
        "interval": candidate["interval"],
        "exclusions": sorted(exclusions, key=sp.default_sort_key),
        "relations": [
            sp.Eq(item.lhs, _rational_form(item.rhs.xreplace(fixed)), evaluate=False)
            for item in candidate["parameter_relations"]
            if item not in candidate.get("integration_constant_relations", ())
        ],
        "conditions": sorted(normalized_conditions, key=sp.default_sort_key),
    }


def proves_same_profile(left: sp.Expr, right: sp.Expr, conditions: Conditions) -> bool:
    difference = left - right
    if sp.count_ops(difference) > 120:
        return False
    if difference.has(sp.tanh, sp.coth, sp.sinh, sp.cosh, sp.sin, sp.cos, sp.tan):
        difference = difference.rewrite(sp.exp)
    return zero_under(difference, conditions)


def profile_relation(
    left: sp.Expr,
    right: sp.Expr,
    source: Conditions,
    target: Conditions,
    source_exclusions: tuple[sp.Expr, ...],
    target_exclusions: tuple[sp.Expr, ...],
    specialization: dict[sp.Symbol, sp.Expr],
    *,
    continuity: bool = False,
) -> str:
    """Prove equality or inclusion on a real domain with explicit restrictions."""
    from .conditions import normalize_constraints
    from .equation import specialize

    common = set(normalize_constraints(target))
    inherited = set(normalize_constraints(specialize(source, specialization)))
    if sp.S.false in inherited or not inherited <= common:
        return "unproved"
    if not {item.xreplace(specialization) for item in source_exclusions} <= set(
        target_exclusions
    ):
        return "unproved"
    if not proves_same_profile(left.xreplace(specialization), right, target):
        return "unproved"
    if continuity:
        # A polynomial in the varied parameters is continuous throughout the
        # matched domain when its guards and excluded points do not vary.
        varied = tuple(specialization)
        if (
            not varied
            or not left.is_polynomial(*varied)
            or any(item.has(*varied) for item in (*source, *source_exclusions))
        ):
            return "unproved"
        return "limit"
    if (
        specialization
        or inherited != common
        or set(source_exclusions) != set(target_exclusions)
    ):
        return "specialization"
    return "equivalent"
