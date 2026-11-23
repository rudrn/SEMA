"""Check candidates against the original equation using branch-aware substitution."""

from __future__ import annotations

from dataclasses import replace
from multiprocessing import current_process

import sympy as sp

from sem_core_utils.workers import run_stream

from sem_core.domain import Limits, SEMError, UnsupportedError, VerificationResult, substitute_auxiliary
from sem_core.domain.conditions import (canonical_conditions, denominator_conditions, radical_conditions,
                                        specialize_conditions, unique_conditions)
from sem_core.simplest import solution_branches, verify_auxiliary
from sem_core.simplest.branches import residual_status, simplify_residual
from sem_core.simplest.parametric import parameter_derivative
from sem_core.symbolic import Derivation, normal_form
from sem_core.symbolic.reduction import substitute_field, wave_coordinates


def specialize_branch(branch, values):
    if branch is None or not values:
        return branch

    def apply(value):
        return value.subs(values, simultaneous=True) if value is not None else None

    parameter = branch.parametrization
    if parameter:
        parameter = replace(parameter, profile=apply(parameter.profile), rate=apply(parameter.rate),
                            interval=apply(parameter.interval), reference=apply(parameter.reference),
                            shift=apply(parameter.shift), coordinate=apply(parameter.coordinate),
                            conditions=specialize_conditions(parameter.conditions, values))
    return replace(branch, expression=apply(branch.expression), stationary=apply(branch.stationary),
                   conditions=specialize_conditions(branch.conditions, values), domain=apply(branch.domain),
                   initial=tuple(map(apply, branch.initial)) if branch.initial else None,
                   velocity=apply(branch.velocity), elliptic=tuple(map(apply, branch.elliptic)),
                   parametrization=parameter)


def materialize(candidate):
    values = candidate.substitutions
    auxiliary = substitute_auxiliary(candidate.auxiliary, values)
    expression = candidate.ansatz.expression.subs(values, simultaneous=True)
    branch = specialize_branch(candidate.branch, values)
    if branch is None:
        branches = solution_branches(auxiliary, include_stationary=False)
        branch = next((item for item in branches if item.availability == "explicit"), None)
        if branch is None:
            branch = next(iter(branches), None)
    return auxiliary, expression, branch


def _profile(expression, auxiliary, branch):
    if branch.stationary is not None:
        return expression.subs({auxiliary.w: branch.stationary, auxiliary.v: 0}, simultaneous=True)
    if branch.expression is not None:
        return expression.subs({auxiliary.w: branch.expression,
                                auxiliary.v: branch.expression.diff(auxiliary.z)}, simultaneous=True)
    return None


def _original_jets(equation, reduction, derivative, limits):
    if equation.kind == "ode":
        coordinate = equation.independent[0]
        phase = sp.S.Zero
        phase_rates = {}
        rates = {equation.independent[0]: sp.S.One}
        conditions = ()
    else:
        if reduction is None:
            raise UnsupportedError("PDE verification requires its wave reduction")
        coordinate, phase, conditions = wave_coordinates(equation, reduction)
        rates = {variable: coordinate.diff(variable) for variable in equation.independent}
        phase_rates = {variable: sp.I*phase.diff(variable) for variable in equation.independent}
    complex_envelope = equation.kind == "pde" and reduction.kind == "complex"
    actual_carrier = sp.exp(sp.I*phase)
    carrier = sp.exp(sp.I*sp.Dummy("carrier_phase", real=True)) if complex_envelope else actual_carrier
    jets = {}
    if complex_envelope:
        concrete_derivative = derivative

        def derivative(order):
            if order not in jets:
                jets[order] = sp.Dummy(f"y{order}", real=True)
            return jets[order]

    replacements = {equation.dependent: derivative(0)}
    for item in equation.expression.atoms(sp.Derivative):
        if item.expr != equation.dependent:
            raise UnsupportedError("derivatives must directly apply to the dependent field")
        limits.check_order(len(item.variables))
        operator = [sp.S.One]
        for variable in item.variables:
            previous = operator
            carrier_rate = phase_rates.get(variable, sp.S.Zero)
            operator = [carrier_rate*previous[0]]
            operator.extend(carrier_rate*previous[j]+rates[variable]*previous[j-1]
                            for j in range(1, len(previous)))
            operator.append(rates[variable]*previous[-1])
        replacements[item] = sum(coefficient*derivative(j) for j, coefficient in enumerate(operator)
                                 if coefficient != 0)
    if complex_envelope:
        replacements = {key: value*carrier for key, value in replacements.items()}
    raw = equation.expression.xreplace(replacements)
    original_domain = tuple(condition.xreplace(replacements)
                            for condition in (*denominator_conditions(equation.expression),
                                              *equation.assumptions, *equation.constraints))
    if complex_envelope:
        # Strip the unit carrier while the real envelope jets are abstract.
        # In particular |jet|^(2n) = jet^(2n) on the declared real branch.
        residual = sp.expand(sp.powsimp(raw/carrier, force=True))
        concrete = {symbol: concrete_derivative(order) for order, symbol in jets.items()}
        raw = residual.xreplace({**concrete, carrier: actual_carrier,
                                 carrier.args[0]: sp.I*phase})
        original_domain = tuple(condition.xreplace({**concrete, carrier: actual_carrier,
                                                    carrier.args[0]: sp.I*phase})
                                for condition in original_domain)
    return raw, unique_conditions(conditions, original_domain), coordinate, actual_carrier


def _guarded_verification(operation, args, kwargs):
    try:
        return operation(*args, **kwargs)
    except UnsupportedError as exc:
        return VerificationResult("unsupported", None, diagnostics=(str(exc),))
    except (SEMError, TypeError, NotImplementedError, sp.PolynomialError) as exc:
        return VerificationResult("inconclusive", None, diagnostics=(str(exc),))


def _verification_worker(sender, operation, args, kwargs):
    try:
        sender.send(("done", _guarded_verification(operation, args, kwargs)))
    finally:
        sender.close()


def _bounded_verification(operation, args, kwargs, limits):
    if current_process().daemon and limits.timeout_seconds > 0:
        return _guarded_verification(operation, args, kwargs)
    messages, expired = run_stream(_verification_worker, (operation, args, kwargs), limits.timeout_seconds)
    if expired:
        return VerificationResult("timeout", None, diagnostics=("symbolic time budget expired",))
    if not messages:
        return VerificationResult("inconclusive", None, diagnostics=("verification worker exited without a result",))
    return messages[0][1]


def verify_solution(equation, candidate, *, limits: Limits = Limits()):
    return _bounded_verification(_verify, (equation, candidate, limits), {}, limits)


def _wave_values(reduction, values):
    if reduction is None:
        return None
    return replace(reduction, **{key: sp.sympify(getattr(reduction, key)).subs(values, simultaneous=True)
                                 for key in ("k", "omega", "shift", "speed")})


def _parameter_equalities(expression, conditions, independent):
    for condition in conditions:
        if not isinstance(condition, sp.Equality):
            continue
        lhs, rhs = condition.args
        if isinstance(lhs, sp.Symbol) and lhs not in independent and not rhs.has(lhs):
            expression = expression.subs(lhs, rhs)
        elif isinstance(rhs, sp.Symbol) and rhs not in independent and not lhs.has(rhs):
            expression = expression.subs(rhs, lhs)
    return expression


def _verify(equation, candidate, limits):
    values = candidate.substitutions
    if any(sp.sympify(value).has(sp.Float) for value in values.values()):
        return VerificationResult("rejected", None, diagnostics=("exact verification requires exact substitutions",))
    domain = candidate.domain.subs(values, simultaneous=True)
    if domain.is_empty is True:
        return VerificationResult("rejected", None, diagnostics=("candidate domain is empty",))
    auxiliary, expression, branch = materialize(candidate)
    if branch is None and not expression.has(auxiliary.w, auxiliary.v):
        return _verify_explicit(equation, expression, candidate.reduction, values=values,
                                conditions=unique_conditions(candidate.conditions, candidate.ansatz.conditions,
                                                             denominator_conditions(candidate.ansatz.expression)),
                                limits=limits)
    if branch is None:
        return VerificationResult("unsupported", None, diagnostics=("select an auxiliary branch",))
    branch_check = verify_auxiliary(auxiliary, branch)
    if branch_check.status not in {"exact_verified", "conditional_exact"}:
        return VerificationResult(branch_check.status, branch_check.residual, branch_check.conditions,
                                  ("auxiliary branch failed verification", *branch_check.diagnostics))
    if sp.Intersection(domain, branch.domain).is_empty is True:
        return VerificationResult("rejected", None, diagnostics=("candidate and branch domains do not intersect",))
    reduction = _wave_values(candidate.reduction, values)
    wave_conditions = reduction.constraints if reduction else ()
    equation = replace(equation, expression=equation.expression.subs(values, simultaneous=True),
                       constraints=unique_conditions(equation.constraints, denominator_conditions(equation.expression)))
    explicit = _profile(expression, auxiliary, branch)
    param = branch.parametrization
    checks = unique_conditions(specialize_conditions(
        (*wave_conditions, *candidate.conditions, *candidate.ansatz.conditions,
         *denominator_conditions(candidate.ansatz.expression)), values),
        branch_check.conditions, denominator_conditions(expression), radical_conditions(expression))
    if equation.kind == "pde" and reduction and reduction.kind == "complex":
        if expression.is_real is False:
            return VerificationResult("rejected", None, checks, ("the envelope must be real",))
        if expression.is_real is None:
            checks = unique_conditions(checks, (sp.Q.real(expression),))
    extra = ()
    derivatives = {}
    if explicit is not None:
        substitutions = {auxiliary.w: _profile(auxiliary.w, auxiliary, branch),
                         auxiliary.v: _profile(auxiliary.v, auxiliary, branch)}
        checks = unique_conditions(specialize_conditions(checks, substitutions),
                                   denominator_conditions(explicit), radical_conditions(explicit))

        def derivative(order):
            if order not in derivatives:
                derivatives[order] = limits_checked(sp.diff(explicit, auxiliary.z, order), limits)
            return derivatives[order]

    elif param:
        substitutions = {auxiliary.w: param.profile, auxiliary.v: parameter_derivative(param.profile, param, 1)}
        checks = specialize_conditions(checks, substitutions)
        parameter_expression = expression.subs(substitutions, simultaneous=True)
        derivatives[0] = parameter_expression

        def derivative(order):
            for j in range(len(derivatives), order+1):
                derivatives[j] = limits_checked(simplify_residual(
                    parameter_derivative(derivatives[j-1], param, 1)), limits)
            return derivatives[order]

    else:
        derivation = Derivation(auxiliary, limits=limits, velocity=branch.velocity)

        def derivative(order):
            return derivation.derivative(expression, order)

        extra = (auxiliary.w, auxiliary.v)
    raw, original_conditions, coordinate, carrier = _original_jets(equation, reduction, derivative, limits)
    raw = raw.subs(values, simultaneous=True)
    limits.check_expression(raw)
    if explicit is None and not param:
        form = normal_form(raw, auxiliary, velocity=branch.velocity, limits=limits)
        raw = form.expression
        checks = unique_conditions(checks, form.conditions, derivation.conditions)
    raw = simplify_residual(_parameter_equalities(raw, canonical_conditions(
                                                    unique_conditions(checks, original_conditions)),
                                                {*equation.independent, auxiliary.z, *extra,
                                                 *((param.xi,) if param else ())}))
    if param is None:
        raw = raw.subs(auxiliary.z, coordinate)
        checks = tuple(condition.subs(auxiliary.z, coordinate) for condition in checks)
        original_conditions = tuple(condition.subs(auxiliary.z, coordinate)
                                    for condition in original_conditions)
    checks = canonical_conditions(unique_conditions(checks, specialize_conditions(original_conditions, values)))
    independent = (*equation.independent, *extra, *((param.xi,) if param else ()))
    # A nonzero normal form may still vanish on an unselected special component.
    if extra and not branch.elliptic:
        independent = ()
    verdict = residual_status(raw, checks, independent=independent)
    return replace(verdict, residual=raw*carrier)


def limits_checked(expression, limits):
    limits.check_expression(expression)
    return expression


def verify_explicit(equation, profile, reduction=None, *, values=None, conditions=(), limits=Limits()):
    return _bounded_verification(_verify_explicit, (equation, profile, reduction),
                                 {"values": values, "conditions": conditions, "limits": limits}, limits)


def _verify_explicit(equation, profile, reduction=None, *, values=None, conditions=(), limits=Limits()):
    values = values or {}
    reduction = _wave_values(reduction, values)
    profile = sp.sympify(profile)
    conditions = unique_conditions(conditions, denominator_conditions(profile), radical_conditions(profile))
    profile = profile.subs(values, simultaneous=True)
    if profile.has(sp.Float, sp.nan, sp.zoo, sp.oo, -sp.oo):
        return VerificationResult("rejected", None, diagnostics=("an exact finite profile is required",))
    field = profile
    if equation.kind == "pde":
        if reduction is None:
            return VerificationResult("unsupported", None, diagnostics=("PDE verification requires wave coordinates",))
        coordinate, phase, guards = wave_coordinates(equation, reduction)
        conditions = unique_conditions(guards, tuple(condition.subs(reduction.z, coordinate)
                                                    for condition in conditions))
        field = profile.subs(reduction.z, coordinate)*sp.exp(sp.I*phase)
    equation = replace(equation, expression=equation.expression.subs(values, simultaneous=True),
                       constraints=unique_conditions(equation.constraints, denominator_conditions(equation.expression)))
    raw = substitute_field(equation, field, limits)
    replacements = {equation.dependent: field}
    replacements.update({item: sp.diff(field, *item.variable_count)
                         for item in equation.expression.atoms(sp.Derivative)})
    wave_conditions = reduction.constraints if reduction else ()
    checks = canonical_conditions(unique_conditions(
        specialize_conditions(unique_conditions(conditions, wave_conditions), values),
        denominator_conditions(field), radical_conditions(field),
        tuple(item.xreplace(replacements) for item in denominator_conditions(equation.expression)),
        specialize_conditions(tuple(item.xreplace(replacements)
                                    for item in (*equation.constraints, *equation.assumptions)), values)))
    raw = _parameter_equalities(raw, checks, set(equation.independent))
    return residual_status(simplify_residual(raw), checks, independent=equation.independent)
