"""Real branches and their independent differential identities."""

from __future__ import annotations

import sympy as sp

from sem_core.domain import AuxiliaryBranch, AuxiliarySpec, AuxiliaryValidation, SEMError, VerificationResult
from sem_core.domain.conditions import (conflicts, denominator_conditions, radical_conditions,
                                        unique_conditions)
from . import _CATALOG


def validate(auxiliary: AuxiliarySpec) -> AuxiliaryValidation:
    _symbols, template, squared, _availability, _source = _CATALOG[auxiliary.id]
    coefficients = sp.Poly(auxiliary.polynomial, auxiliary.w)
    degree = -1 if coefficients.is_zero else int(coefficients.degree())
    repeated = ()
    if degree > 0 and not auxiliary.polynomial.free_symbols - {auxiliary.w}:
        gcd = sp.gcd(coefficients, coefficients.diff())
        try:
            repeated = tuple(dict.fromkeys(gcd.real_roots()))
        except (NotImplementedError, sp.PolynomialError):
            repeated = tuple(root for root in sp.roots(gcd) if root.is_real)
    conditions = tuple(sp.Q.real(value) for value in auxiliary.parameters.values() if value.is_real is None)
    nominal = sp.degree(template, auxiliary.w)
    if degree == nominal:
        conditions = unique_conditions(conditions, (sp.Ne(coefficients.LC(), 0),))
    return AuxiliaryValidation(degree, degree < nominal, repeated, conditions)


def singularity_orders(auxiliary):
    degree = validate(auxiliary).degree
    scale = 2 if auxiliary.squared else 1
    return (sp.Rational(scale, degree-scale),) if degree > scale else ()


def _stationary(auxiliary):
    poly = sp.Poly(auxiliary.polynomial, auxiliary.w)
    if poly.is_zero:
        root = sp.Symbol("w0", real=True)
        return [AuxiliaryBranch("stationary", "explicit", root, stationary=root)]
    try:
        roots = poly.real_roots() if not (poly.as_expr().free_symbols - {auxiliary.w}) else []
    except (NotImplementedError, sp.PolynomialError):
        roots = []
    if not roots and poly.degree() <= 4:
        roots = list(sp.roots(poly))
    return [AuxiliaryBranch(f"stationary_{index}", "explicit", root,
                            () if root.is_real else (sp.Q.real(root),), stationary=root)
            for index, root in enumerate(dict.fromkeys(roots)) if root.is_real is not False]


def _riccati(auxiliary, shift):
    w, z, p = auxiliary.w, auxiliary.z, auxiliary.polynomial
    coefficients = sp.Poly(p, w)
    a, b, c = (coefficients.nth(i) for i in (2, 1, 0))
    u = z - shift
    amplitude = sp.Symbol("B", real=True, nonzero=True)
    if a.is_zero:
        if b.is_zero:
            return [] if c.is_zero else [AuxiliaryBranch("linear", "explicit", c*u)]
        return [AuxiliaryBranch("exponential", "explicit", -c/b + amplitude*sp.exp(b*u),
                                unique_conditions((sp.Ne(b, 0),))),
                AuxiliaryBranch("linear", "explicit", c*u, unique_conditions((sp.Eq(b, 0),)))] if b.is_zero is None else [
                    AuxiliaryBranch("exponential", "explicit", -c/b + amplitude*sp.exp(b*u))]
    discriminant = sp.factor(b**2 - 4*a*c)
    center = -b/(2*a)
    branches = []
    guard = (sp.Ne(a, 0),)
    if discriminant.is_positive is not False:
        rate = sp.sqrt(discriminant)/2
        conditions = unique_conditions(guard, (sp.Gt(discriminant, 0),))
        branches.extend([
            AuxiliaryBranch("tanh", "explicit", center - rate/a*sp.tanh(rate*u), conditions),
            AuxiliaryBranch("coth", "explicit", center - rate/a*sp.coth(rate*u),
                            unique_conditions(conditions, (sp.Ne(sp.sinh(rate*u), 0),)),
                            sp.Complement(sp.S.Reals, sp.FiniteSet(shift))),
        ])
    if discriminant.is_negative is not False:
        rate = sp.sqrt(-discriminant)/2
        conditions = unique_conditions(guard, (sp.Lt(discriminant, 0), sp.Ne(sp.cos(rate*u), 0)))
        branches.append(AuxiliaryBranch("tan", "explicit", center + rate/a*sp.tan(rate*u), conditions,
                                        sp.Interval.open(shift-sp.pi/(2*rate), shift+sp.pi/(2*rate))))
    if discriminant.is_zero is not False:
        branches.append(AuxiliaryBranch("reciprocal", "explicit", center - 1/(a*u),
                                        unique_conditions(guard, (sp.Eq(discriminant, 0), sp.Ne(u, 0))),
                                        sp.Complement(sp.S.Reals, sp.FiniteSet(shift))))
    if a.is_zero is None:
        if b.is_zero is not True:
            branches.append(AuxiliaryBranch("exponential", "explicit", -c/b+amplitude*sp.exp(b*u),
                                            unique_conditions((sp.Eq(a, 0), sp.Ne(b, 0)))))
        if b.is_zero is not False and c.is_zero is not True:
            branches.append(AuxiliaryBranch("linear", "explicit", c*u,
                                            unique_conditions((sp.Eq(a, 0), sp.Eq(b, 0), sp.Ne(c, 0)))))
    return branches


def weierstrass_invariants(auxiliary):
    poly = sp.Poly(auxiliary.polynomial, auxiliary.w)
    if poly.degree() != 3:
        raise SEMError("Weierstrass normalization requires a cubic")
    a, b, c, d = poly.all_coeffs()
    return b**2/12-a*c/4, -b**3/216+a*b*c/48-a**2*d/16


def _elliptic(auxiliary, shift):
    w = auxiliary.w
    polynomial = sp.Poly(auxiliary.polynomial, w)
    if polynomial.degree() not in {3, 4} or polynomial.as_expr().free_symbols - {w}:
        return []
    try:
        roots = polynomial.real_roots()
    except (NotImplementedError, sp.PolynomialError):
        return []
    if len(roots) != polynomial.degree() or len(set(roots)) != len(roots):
        return []
    lead = polynomial.LC()
    sn2 = sp.Dummy("sn2", real=True)
    if len(roots) == 3:
        lo, mid, hi = roots
        if lead < 0:
            lo, mid, hi = hi, mid, lo
        positive = lead*(hi-lo)
        rate = sp.sqrt(positive)/2
        modulus_squared = (mid-lo)/(hi-lo)
        period = 2*sp.elliptic_k(modulus_squared)/rate
        return [
            AuxiliaryBranch("weierstrass_bounded", "explicit",
                            elliptic=(sn2, lo+(mid-lo)*sn2, rate, modulus_squared, shift)),
            AuxiliaryBranch("weierstrass_pole", "explicit",
                            domain=sp.Interval.open(shift, shift+period),
                            elliptic=(sn2, lo+(hi-lo)/sn2, rate, modulus_squared, shift)),
        ]
    r1, r2, r3, r4 = roots
    labels = [(r2, r1, r4, r3)] if lead > 0 else [(r1, r4, r3, r2), (r3, r2, r1, r4)]
    branches = []
    for index, (q1, q2, q3, q4) in enumerate(labels, start=1):
        rate = sp.sqrt(lead*(q2-q4)*(q1-q3))/2
        modulus_squared = (q2-q3)*(q1-q4)/((q1-q3)*(q2-q4))
        t = (q1-q4)*sn2/(q2-q4)
        pullback = (q1-t*q2)/(1-t)
        branches.append(AuxiliaryBranch(f"jacobi_bounded_{index}", "explicit",
                                        elliptic=(sn2, pullback, rate, modulus_squared, shift)))
    return branches


def _sqrt_polynomial(polynomial, w):
    if polynomial == 0:
        return None
    factors = sp.factor_list(polynomial, w)
    coefficient, terms = factors
    if coefficient.is_nonnegative is not True or any(power % 2 for _factor, power in terms):
        return None
    return sp.sqrt(coefficient)*sp.prod(factor**(power//2) for factor, power in terms)


def solution_branches(auxiliary, *, shift=sp.S.Zero, initial=None, sign=1, velocity=None,
                      include_stationary=True, optik=None):
    shift = sp.sympify(shift)
    if shift.has(sp.Float) or shift.is_real is False or shift.has(auxiliary.z, auxiliary.w, auxiliary.v):
        raise SEMError("branch shift must be real, exact, and independent of the coordinates")
    if sign not in {-1, 1}:
        raise SEMError("branch sign must be ±1")
    p, w, z = auxiliary.polynomial, auxiliary.w, auxiliary.z
    branches = []
    if auxiliary.id == "logistic":
        k = auxiliary.parameters["k"]
        if k.is_zero is not True:
            branches.append(AuxiliaryBranch("logistic", "explicit", 1/(1+sp.exp(k*(z-shift))),
                                            unique_conditions((sp.Ne(k, 0),))))
            branches.append(AuxiliaryBranch("logistic_pole", "explicit", 1/(1-sp.exp(k*(z-shift))),
                                            unique_conditions((sp.Ne(k, 0), sp.Ne(z, shift))),
                                            sp.Complement(sp.S.Reals, sp.FiniteSet(shift))))
    elif auxiliary.id == "riccati":
        branches.extend(_riccati(auxiliary, shift))
    elif auxiliary.id == "quartic_solitary":
        mu, beta, alpha = (auxiliary.parameters[key] for key in ("mu", "beta", "alpha"))
        if mu.is_positive is not False:
            exponent = sp.exp(sp.sqrt(mu)*(z-shift))
            denominator = exponent**2 + 2*beta*exponent + beta**2 + 4*alpha*mu
            branches.append(AuxiliaryBranch("quartic_solitary", "explicit", 4*mu*exponent/denominator,
                                            unique_conditions((sp.Gt(mu, 0), sp.Ne(denominator, 0)))))
    elif auxiliary.id in {"jacobi_quartic", "weierstrass_cubic"}:
        branches.extend(_elliptic(auxiliary, shift))
    if optik is not None:
        from .parametric import optik_branch

        branches.append(optik_branch(auxiliary, **optik))
    if initial is not None:
        if len(initial) != 2:
            raise SEMError("initial data must contain the initial coordinate and value")
        start, value = map(sp.sympify, initial)
        if any(item.has(sp.Float, w, z, auxiliary.v) or item.is_real is False for item in (start, value)):
            raise SEMError("initial data must be exact real constants")
        radicand = p.subs(w, value)
        if auxiliary.squared and radicand.is_negative:
            raise SEMError("initial value is outside the real branch")
        if radicand.is_zero and (not auxiliary.squared or p.diff(w).subs(w, value).is_zero):
            branches.append(AuxiliaryBranch("stationary_initial", "explicit", value, stationary=value))
        else:
            if velocity is not None:
                velocity = sp.sympify(velocity)
                if (not auxiliary.squared or velocity.is_real is False or velocity.has(z, auxiliary.v, sp.Float)
                        or sp.cancel(velocity**2 - p) != 0):
                    raise SEMError("fixed velocity must square to the auxiliary polynomial")
                initial_velocity = velocity.subs(w, value)
                conditions = unique_conditions((sp.Ne(initial_velocity, 0),))
            else:
                conditions = (sp.Ge(radicand, 0),) if auxiliary.squared else (sp.Ne(radicand, 0),)
            branches.append(AuxiliaryBranch("initial_value", "numerical_only", initial=(start, value),
                                            sign=sign, conditions=unique_conditions(conditions),
                                            velocity=velocity))
    if auxiliary.squared and velocity is None:
        square = _sqrt_polynomial(p, w)
        if square is not None:
            branches.extend(AuxiliaryBranch(f"square_{label}", "numerical_only", velocity=direction*square,
                                             conditions=(sp.Ne(square, 0),))
                            for direction, label in ((1, "plus"), (-1, "minus")))
    if include_stationary:
        branches.extend(_stationary(auxiliary))
    return tuple(branches)


def residual_status(residual, conditions=(), *, independent=(), diagnostics=()):
    if conflicts(conditions):
        return VerificationResult("rejected", residual, conditions, (*diagnostics, "inconsistent conditions"))
    if residual.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return VerificationResult("rejected", residual, conditions, (*diagnostics, "non-finite residual"))
    if residual == 0:
        status = "conditional_exact" if conditions else "exact_verified"
    elif not residual.free_symbols and residual.is_zero is False:
        status = "rejected"
    elif residual.free_symbols <= set(independent) and residual.is_zero is False:
        status = "rejected"
    else:
        status = "inconclusive"
    return VerificationResult(status, residual, conditions, diagnostics)


def simplify_residual(expression):
    value = sp.cancel(sp.together(expression))
    if value == 0:
        return value
    return sp.simplify(value)


def verify_auxiliary(auxiliary, branch):
    from .parametric import parameter_derivative

    w, z, p = auxiliary.w, auxiliary.z, auxiliary.polynomial
    conditions = branch.conditions
    if branch.domain.is_empty is True or branch.sign not in {-1, 1}:
        return VerificationResult("rejected", None, conditions, ("invalid branch domain or sign",))
    if branch.stationary is not None:
        if branch.stationary.has(z, w, auxiliary.v) or branch.stationary.is_real is False:
            return VerificationResult("rejected", None, conditions, ("invalid stationary value",))
        residual = p.subs(w, branch.stationary)
    elif branch.parametrization is not None:
        param = branch.parametrization
        from .parametric import verify_parametrization
        checks = verify_parametrization(param)
        if checks.status not in {"exact_verified", "conditional_exact"}:
            return checks
        velocity = parameter_derivative(param.profile, param, 1)
        residual = (velocity**2 if auxiliary.squared else velocity)-p.subs(w, param.profile)
        conditions = unique_conditions(conditions, checks.conditions)
    elif branch.elliptic:
        s, pullback, rate, m, shift = branch.elliptic
        velocity_squared = pullback.diff(s)**2 * 4*rate**2*s*(1-s)*(1-m*s)
        residual = velocity_squared-p.subs(w, pullback)
        conditions = unique_conditions(conditions, (sp.Gt(rate, 0), sp.Ge(m, 0), sp.Lt(m, 1)),
                                       denominator_conditions(pullback))
        if any(value.is_real is False for value in (rate, m, shift)):
            return VerificationResult("rejected", residual, conditions, ("non-real elliptic constants",))
        if not auxiliary.squared:
            return VerificationResult("unsupported", residual, conditions)
    elif branch.expression is not None:
        value = branch.expression
        if value.has(sp.Float, sp.zoo, sp.nan, sp.oo, -sp.oo) or value.is_real is False:
            return VerificationResult("rejected", None, conditions, ("non-real or inexact branch formula",))
        derivative = sp.diff(value, z)
        conditions = unique_conditions(conditions, denominator_conditions(value), radical_conditions(value),
                                       (sp.Q.real(value),) if value.is_real is not True else ())
        residual = (derivative**2 if auxiliary.squared else derivative)-p.subs(w, value)
    elif branch.initial is not None:
        start, value = branch.initial
        if any(item.is_real is False or item.has(z, w, auxiliary.v) for item in branch.initial):
            return VerificationResult("rejected", None, conditions, ("invalid initial data",))
        radicand = p.subs(w, value)
        if auxiliary.squared:
            guards = (sp.Ge(radicand, 0), sp.Or(sp.Gt(radicand, 0), sp.Ne(p.diff(w).subs(w, value), 0)))
        else:
            guards = (sp.Ne(radicand, 0),)
        conditions = unique_conditions(conditions, guards)
        residual = branch.velocity**2-p if branch.velocity is not None else sp.S.Zero
    elif branch.velocity is not None and auxiliary.squared:
        residual = branch.velocity**2-p
    else:
        return VerificationResult("unsupported", None, conditions, ("branch has no analytic identity or initial data",))
    for condition in conditions:
        if isinstance(condition, sp.Equality) and isinstance(condition.lhs, sp.Symbol):
            residual = residual.subs(condition.lhs, condition.rhs)
    return residual_status(simplify_residual(residual), conditions,
                           independent=(z, w, *(branch.elliptic[:1])))
