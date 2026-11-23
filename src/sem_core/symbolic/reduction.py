"""Substitution of traveling waves and exact autonomous first integrals."""

from __future__ import annotations

from dataclasses import replace

import sympy as sp

from sem_core.domain import EquationSpec, Limits, ReductionResult, ReductionSpec, SEMError, UnsupportedError
from sem_core.domain.conditions import denominator_conditions, unique_conditions


def substitute_field(equation: EquationSpec, field: sp.Expr, limits: Limits = Limits()) -> sp.Expr:
    limits.check_expression(equation.expression)
    replacements = {equation.dependent: field}
    for derivative in equation.expression.atoms(sp.Derivative):
        if derivative.expr != equation.dependent:
            raise UnsupportedError("derivatives must directly apply to the dependent function")
        limits.check_order(len(derivative.variables))
        replacements[derivative] = sp.diff(field, *derivative.variable_count)
        limits.check_expression(replacements[derivative])
    result = equation.expression.xreplace(replacements).doit()
    limits.check_expression(result)
    return result


def wave_coordinates(equation: EquationSpec, reduction: ReductionSpec):
    if equation.kind != "pde":
        raise SEMError("traveling-wave reduction requires a two-coordinate PDE")
    if reduction.kind not in {"traveling", "complex"}:
        raise SEMError("unknown traveling-wave reduction")
    x, t = equation.independent
    if reduction.z in {x, t} or reduction.z in equation.parameters:
        raise SEMError("wave coordinate must be independent of the original coordinates and parameters")
    k, omega, speed, shift = map(sp.sympify, (reduction.k, reduction.omega, reduction.speed, reduction.shift))
    if any(value.has(sp.Float) or value.free_symbols.intersection({x, t, reduction.z})
           or value.is_real is False for value in (k, omega, speed, shift)):
        raise SEMError("wave and phase parameters must be real constants in exact arithmetic")
    real = tuple(sp.Q.real(value) for value in (k, omega, speed, shift) if value.is_real is None)
    if reduction.kind == "traveling":
        if k.is_zero:
            raise SEMError("spatial wave number k must be nonzero")
        return k*x - omega*t + shift, sp.S.Zero, unique_conditions(real, (sp.Ne(k, 0),))
    if any(variable.is_real is False for variable in (x, t)):
        raise SEMError("complex-envelope coordinates must be real")
    real = unique_conditions(real, tuple(sp.Q.real(variable) for variable in (x, t)
                                         if variable.is_real is None))
    coordinate = x - speed*t + shift
    return coordinate, k*coordinate - omega*t, real


def jet_form(expression, dependent, z, limits: Limits):
    derivatives = expression.atoms(sp.Derivative)
    if any(item.expr != dependent or set(item.variables) != {z} for item in derivatives):
        raise UnsupportedError("expected derivatives with respect to the ODE coordinate")
    order = max((len(item.variables) for item in derivatives), default=0)
    limits.check_order(order)
    jets = tuple(sp.Dummy(f"y{j}") for j in range(order + 1))
    indexed = (dependent, *(sp.diff(dependent, z, j) for j in range(1, order+1)))
    return expression.xreplace(dict(zip(indexed, jets))), jets, indexed


def exact_primitive(expression, dependent, z, limits: Limits):
    """Invert the total derivative by removing one highest jet at a time."""
    residual, jets, indexed = jet_form(expression, dependent, z, limits)
    if residual.has(z):
        raise UnsupportedError("automatic first integration requires an autonomous ODE")
    primitive = sp.S.Zero
    for j in range(len(jets) - 1, 0, -1):
        residual = sp.expand(residual)
        try:
            polynomial = sp.Poly(residual, jets[j])
        except sp.PolynomialError as exc:
            raise UnsupportedError("first integral requires a polynomial in the highest jet") from exc
        if polynomial.degree() > 1:
            raise UnsupportedError("expression is not an exact total derivative")
        # Only differentiation with respect to the preceding jet can produce this highest jet.
        coefficient = polynomial.coeff_monomial(jets[j])
        part = sp.integrate(coefficient, jets[j-1])
        primitive += part
        residual -= sum(part.diff(jets[i])*jets[i+1] for i in range(j))
        limits.check_expression(residual)
    if sp.simplify(residual) != 0:
        raise UnsupportedError("expression is not an exact total derivative")
    primitive = primitive.xreplace(dict(zip(jets, indexed)))
    if sp.simplify(sp.diff(primitive, z) - expression) != 0:
        raise UnsupportedError("the proposed first integral failed independent differentiation")
    return primitive


def default_integration_constant(equation: EquationSpec, coordinate: sp.Expr, phase: sp.Expr) -> sp.Symbol:
    occupied = equation.expression.free_symbols | coordinate.free_symbols | phase.free_symbols
    if any(str(symbol) == "C1" for symbol in occupied):
        return sp.Dummy("C1", real=True)
    return sp.Symbol("C1", real=True)


def reduce_to_ode(equation: EquationSpec, reduction: ReductionSpec,
                  limits: Limits = Limits()) -> ReductionResult:
    coordinate, phase, conditions = wave_coordinates(equation, reduction)
    x, t = equation.independent
    if equation.expression.xreplace({item: sp.S.One for item in (
            equation.dependent, *equation.expression.atoms(sp.Derivative))}).has(x, t):
        raise UnsupportedError("expected a PDE with no explicit coordinate dependence")
    z = reduction.z
    y = sp.Function("y", real=True)(z)
    dk, dt = coordinate.diff(x), coordinate.diff(t)
    if reduction.kind == "traveling":
        replacements = {equation.dependent: y}
    else:
        replacements = {equation.dependent: y}
        carrier_phase = sp.Dummy("carrier_phase", real=True)
        carrier = sp.exp(sp.I*carrier_phase)
        nonlinear = equation.expression.xreplace({equation.dependent: y*carrier,
                                                  **{d: d for d in equation.expression.atoms(sp.Derivative)}})
        # Taking Abs and conjugates with real phase before expanding keeps each
        # gauge-covariant monomial proportional to the same phase.
        expression = nonlinear
    for derivative in equation.expression.atoms(sp.Derivative):
        if derivative.expr != equation.dependent:
            raise UnsupportedError("derivatives must directly apply to the dependent function")
        limits.check_order(len(derivative.variables))
        term = y
        for variable in derivative.variables:
            rate = dk if variable == x else dt
            derivative_term = rate*term.diff(z)
            if reduction.kind == "complex":
                derivative_term += sp.I*phase.diff(variable)*term
            term = derivative_term
        replacements[derivative] = term
    imaginary = sp.S.Zero
    if reduction.kind == "traveling":
        reduced = sp.expand(equation.expression.xreplace(replacements))
    else:
        derivatives = {d: carrier*replacements[d] for d in replacements if d != equation.dependent}
        phase_removed = sp.expand(sp.powsimp(expression.xreplace(derivatives)/carrier, force=True))
        if phase_removed.has(x, t, carrier_phase):
            raise UnsupportedError("PDE does not have a common carrier phase")
        jets_expr, jets, indexed = jet_form(phase_removed, y, z, limits)
        real_jets = tuple(sp.Dummy(real=True) for _ in jets)
        values = dict(zip(real_jets, indexed))
        # Unspecified physical/phase constants are required to be real in this reduction.
        parameters = jets_expr.free_symbols - set(jets) - {z}
        if any(symbol.is_real is False for symbol in parameters):
            raise SEMError("complex-envelope coefficients must be real")
        real_parameters = {symbol: sp.Dummy(real=True) for symbol in parameters if symbol.is_real is None}
        values.update({dummy: symbol for symbol, dummy in real_parameters.items()})
        complex_expr = jets_expr.xreplace({**dict(zip(jets, real_jets)), **real_parameters})
        reduced, imaginary = (sp.expand(part).xreplace(values) for part in complex_expr.as_real_imag())
        conditions = unique_conditions(conditions, tuple(sp.Q.real(symbol) for symbol in real_parameters))
    first_integral = None
    if reduction.integrate:
        first_integral = exact_primitive(reduced, y, z, limits)
        constant = reduction.integration_constant
        if constant is None:
            constant = default_integration_constant(equation, coordinate, phase)
            reduction = replace(reduction, integration_constant=constant)
        constant = sp.sympify(constant)
        if constant.has(z, x, t, sp.Float):
            raise SEMError("integration constant must be an exact constant")
        reduced = first_integral + constant
    model_constraints = unique_conditions(equation.constraints, reduction.constraints, conditions,
                                          denominator_conditions(reduced), denominator_conditions(imaginary))
    ode_constraints = tuple(condition for condition in model_constraints if not condition.has(x, t))
    ode_assumptions = tuple(condition for condition in equation.assumptions if not condition.has(x, t))
    parameter_set = reduced.free_symbols | imaginary.free_symbols
    for condition in (*ode_constraints, *ode_assumptions):
        parameter_set.update(condition.free_symbols)
    parameters = tuple(sorted(parameter_set - {z}, key=sp.default_sort_key))
    ode = EquationSpec(reduced, (z,), y, parameters, ode_assumptions, ode_constraints, equation.source)
    return ReductionResult(ode, replace(reduction, original=equation), coordinate, phase, imaginary,
                           first_integral, model_constraints)
