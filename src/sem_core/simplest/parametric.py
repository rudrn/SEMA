"""Exact composition and source branches from Optik (2022)."""

from __future__ import annotations

from dataclasses import replace

import sympy as sp

from sem_core.domain import AuxiliaryBranch, Limits, Parametrization, SEMError, Source, UnsupportedError, W
from sem_core.domain.conditions import conflicts, denominator_conditions, radical_conditions, unique_conditions

from sem_core.symbolic.residual import residual_status, simplify_residual

from .catalog import DOI_OPTIK, get_auxiliary


def parameter_derivative(expression, parameter, order, *, limits=Limits()):
    limits.check_order(order)
    for _ in range(order):
        expression = parameter.rate * sp.diff(expression, parameter.xi)
        limits.check_expression(expression)
    return expression


def verify_parametrization(parameter):
    xi = parameter.xi
    interval_conditions = (parameter.interval.as_relational(xi),) if parameter.interval != sp.S.Reals else ()
    at_reference = parameter.rate.subs(xi, parameter.reference)
    real = tuple(sp.Q.real(value) for value in (parameter.profile, parameter.rate) if value.is_real is not True)
    conditions = unique_conditions(parameter.conditions, interval_conditions,
                                   denominator_conditions(parameter.profile), denominator_conditions(parameter.rate),
                                   radical_conditions(parameter.profile), radical_conditions(parameter.rate),
                                   real, (sp.Ne(parameter.rate, 0), sp.Ne(at_reference, 0),
                                          parameter.interval.contains(parameter.reference)))
    if parameter.coordinate is None:
        residual = sp.S.Zero
    else:
        residual = simplify_residual(parameter.rate*parameter.coordinate.diff(xi)-1)
        if parameter.interval.contains(parameter.reference) == sp.S.true:
            residual_at_origin = simplify_residual(parameter.coordinate.subs(xi, parameter.reference)-parameter.shift)
            if residual_at_origin != 0:
                return residual_status(residual_at_origin, conditions, independent=(xi,),
                                       diagnostics=("coordinate primitive has the wrong normalization",))
        conditions = unique_conditions(conditions, denominator_conditions(parameter.coordinate),
                                       (sp.Q.real(parameter.coordinate),) if parameter.coordinate.is_real is not True else ())
    return residual_status(residual, conditions, independent=(xi,))


def compose_parametrization(profile, xi, polynomial, rate, *, variable=W, interval=sp.S.Reals,
                            reference=sp.S.Zero, shift=sp.S.Zero, coordinate=None, conditions=(), source=None):
    """Compose a known F with xi'=g(F), checking F_xi²=P(F)."""
    if (not isinstance(xi, sp.Symbol) or xi.is_real is False or xi == variable
            or not isinstance(interval, sp.Interval)):
        raise SEMError("an explicit real parameter and a connected interval are required")
    profile, polynomial, rate, reference, shift = map(sp.sympify, (profile, polynomial, rate, reference, shift))
    coordinate = sp.sympify(coordinate) if coordinate is not None else None
    items = (profile, polynomial, rate, reference, shift, *((coordinate,) if coordinate is not None else ()))
    if any(value.has(sp.Float) for value in items) or any(value.has(xi) for value in (reference, shift)):
        raise SEMError("parametrization requires exact constants and expressions")
    if polynomial.has(xi) or rate.has(xi) or not polynomial.is_polynomial(variable):
        raise SEMError("the base polynomial and composition rate must be functions of F")
    if interval.is_empty is True or interval.contains(reference) == sp.S.false:
        raise SEMError("the reference coordinate must belong to the parameter interval")
    if reference.is_real is False or shift.is_real is False:
        raise SEMError("reference and shift must be real")
    square = simplify_residual(profile.diff(xi)**2-polynomial.subs(variable, profile))
    if square != 0:
        raise SEMError(f"base profile does not verify F_xi²=P(F): {square}")
    param = Parametrization(xi, profile, rate.subs(variable, profile), interval, reference,
                           shift, coordinate, tuple(conditions), source)
    verification = verify_parametrization(param)
    if verification.status not in {"exact_verified", "conditional_exact"}:
        raise SEMError("invalid, noninvertible or unverified parametrization")
    return param


def square_root_parametrization(parameter, *, sign=1):
    if sign not in {-1, 1}:
        raise SEMError("square-root branch sign must be ±1")
    check = sp.Gt(parameter.profile, 0)
    if check == sp.S.false:
        raise SEMError("square-root composition requires a strictly positive radicand")
    return replace(parameter, profile=sign*sp.sqrt(parameter.profile),
                   conditions=unique_conditions(parameter.conditions, (check,)))


def _optik_data(family, *, m0, m1, rate=1, mu=1, beta=1, alpha=1,
                xi_shift=0, direction=1, sign=1, z_shift=0, interval=sp.S.Reals,
                coordinate_method="auto"):
    if family not in {"optik_8", "optik_10", "optik_12"}:
        raise SEMError("parametric source branch requires optik_8, optik_10 or optik_12")
    m0, m1, rate, mu, beta, alpha, xi_shift, z_shift = map(
        sp.sympify, (m0, m1, rate, mu, beta, alpha, xi_shift, z_shift))
    if coordinate_method not in {"auto", "analytic", "quadrature"}:
        raise SEMError("coordinate_method must be auto, analytic or quadrature")
    if direction not in {-1, 1}:
        raise SEMError("parametrization direction must be ±1")
    if any(value.is_real is False or value.has(sp.Float, W) for value in
           (m0, m1, rate, mu, beta, alpha, xi_shift, z_shift)):
        raise SEMError("Optik branch parameters must be exact and real")
    xi = sp.Symbol("xi", real=True)
    if any(value.has(xi) for value in (m0, m1, rate, mu, beta, alpha, xi_shift, z_shift)):
        xi = sp.Dummy("xi", real=True)
    shifted = W-m0
    conditions = (sp.Ne(m1, 0),)
    coordinate = None
    if family == "optik_8":
        exponent = sp.exp(rate*(xi-xi_shift))
        if ((m1.is_positive and (m0+m1/4).is_nonpositive)
                or (m1.is_negative and m0.is_nonpositive)):
            raise SEMError("the Optik profile has no strictly positive real radicand")
        profile = m0+m1*exponent/(1+exponent)**2
        polynomial = rate**2*shifted**2*(1-4*shifted/m1)
        transform_rate = W
        reference_source = "(39)–(44), (48)–(55)", "5–6"
        conditions += (sp.Ne(rate, 0),)
        # Real antiderivative of dxi/F on the positive branch. The logarithm
        # implements the real continuation of the printed arctanh expression.
        if m0.is_positive and m1.is_positive and rate.is_zero is False:
            discriminant = sp.sqrt(m1*(4*m0+m1))
            variable = 2*m0*exponent+2*m0+m1
            primitive = xi/m0 - m1/(rate*m0*discriminant)*sp.log(
                (variable-discriminant)/(variable+discriminant))
            coordinate = primitive
    elif family == "optik_10":
        exponent = sp.exp(sp.sqrt(mu)*(xi-xi_shift))
        profile = m0+m1*4*mu*exponent/(exponent**2+2*beta*exponent+beta**2+4*alpha*mu)
        polynomial = mu*shifted**2-beta/m1*shifted**3-alpha/m1**2*shifted**4
        transform_rate = W
        conditions += (sp.Gt(mu, 0), sp.Ne(alpha, 0))
        reference_source = "(59)–(65), (69)–(77)", "7–8"
        delta = sp.factor(mu*(m0**2*alpha-m0*m1*beta-m1**2*mu))
        if delta.is_positive and m0.is_zero is False and mu.is_positive:
            coordinate = xi/m0 - 2*sp.sqrt(mu)*m1/(m0*sp.sqrt(delta))*sp.atan(
                (m0*exponent+m0*beta+2*m1*mu)/(2*sp.sqrt(delta)))
    else:
        if m0.is_nonpositive and (m0+m1).is_nonpositive:
            raise SEMError("the Optik profile has no strictly positive real radicand")
        profile = m0 + m1/(1+sp.exp(rate*(xi-xi_shift)))
        polynomial = rate**2*shifted**2*(1-shifted/m1)**2
        transform_rate = W**sp.Rational(3, 2)
        conditions += (sp.Ne(rate, 0),)
        reference_source = "(81)–(86)", "9"
    conditions = unique_conditions(conditions)
    if conflicts(conditions):
        raise SEMError("degenerate Optik branch parameters")
    if interval.contains(xi_shift) == sp.S.true:
        reference = xi_shift
    elif isinstance(interval, sp.Interval):
        if interval.start.is_finite and interval.end.is_finite:
            reference = (interval.start+interval.end)/2
        else:
            reference = interval.start+1 if interval.start.is_finite else interval.end-1
    else:
        raise SEMError("a real parameter interval is required")
    if coordinate_method == "quadrature":
        coordinate = None
    elif coordinate_method == "analytic" and coordinate is None:
        raise UnsupportedError("the analytic coordinate primitive is unavailable for this branch")
    if coordinate is not None:
        coordinate = z_shift + direction*(coordinate-coordinate.subs(xi, reference))
    # For y = ±sqrt(F), y_z**2 = F_xi**2 * xi_z**2 / (4*F).
    factor = W**2/4 if family != "optik_12" else W**4/4
    squared_rhs = sp.Poly(sp.expand(factor*polynomial.subs(W, W**2)), W)
    degree = int(family.split("_")[-1])
    names = ("C", "A", "a", "b", "c", "d", "e")[:degree//2+1]
    coefficients = [
        sp.factor(squared_rhs.nth(0)),
        *[sp.factor(-power*squared_rhs.nth(2*power)) for power in range(1, degree//2+1)],
    ]
    source = Source(DOI_OPTIK, *reference_source, "V=y², signed y=±sqrt(F), z'=1/xi'",
                    "C=0, coefficient matching, F>0 and a real connected branch.")
    transformed = compose_parametrization(profile, xi, polynomial, direction*transform_rate, interval=interval,
                                          reference=reference, shift=z_shift, coordinate=coordinate,
                                          conditions=conditions, source=source)
    return dict(zip(names, coefficients)), square_root_parametrization(transformed, sign=sign)


def optik_auxiliary(family, **parameters):
    """Construct a registered Optik equation and a matching source parametrization."""
    coefficients, parametrization = _optik_data(family, **parameters)
    auxiliary = replace(get_auxiliary(family, coefficients), availability="implicit_parametric")
    branch = AuxiliaryBranch(f"{family}_parametric", "implicit_parametric", parametrization=parametrization)
    return auxiliary, branch


def optik_branch(auxiliary, **parameters):
    """Attach the source branch to an existing registered Optik equation."""
    coefficients, parametrization = _optik_data(auxiliary.id, **parameters)
    identities = unique_conditions(tuple(sp.Eq(auxiliary.parameters[key], value)
                                          for key, value in coefficients.items()))
    if conflicts(identities):
        raise SEMError("auxiliary coefficients do not match the Optik branch identities")
    return AuxiliaryBranch(f"{auxiliary.id}_parametric", "implicit_parametric",
                           conditions=identities, parametrization=parametrization)
