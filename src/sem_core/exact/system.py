"""Coefficient equations with explicitly chosen unknowns and domain restrictions."""

from __future__ import annotations

import sympy as sp

from sem_core.domain import (AnsatzSpec, AuxiliaryBranch, AuxiliarySpec, CoefficientSystem, EquationSpec,
                             LimitError, Limits, ReductionResult, SEMError, UnsupportedError)
from sem_core.domain.conditions import denominator_conditions, unique_conditions
from sem_core.symbolic import Derivation, normal_form
from sem_core.symbolic.reduction import jet_form


def coefficient_symbols(equation: EquationSpec, auxiliary: AuxiliarySpec, ansatz: AnsatzSpec,
                        branch: AuxiliaryBranch | None = None) -> set[sp.Symbol]:
    """Symbols eligible for coefficient collection or parameter selection."""
    declared = set(ansatz.coefficients) | set(equation.parameters)
    declared.update(auxiliary.polynomial.free_symbols - {auxiliary.w})
    declared.update(ansatz.expression.free_symbols - {auxiliary.w, auxiliary.v, auxiliary.z})
    if branch is not None:
        branch_terms = (*branch.conditions, branch.expression, branch.stationary, branch.velocity,
                        *(branch.initial or ()), *branch.elliptic)
        for item in branch_terms:
            if item is not None:
                declared.update(item.free_symbols - {auxiliary.z, auxiliary.w, auxiliary.v})
    return declared


def build_coefficient_system(equation, auxiliary, ansatz, unknowns=None, *,
                             limits: Limits = Limits(), branch=None) -> CoefficientSystem:
    reduction = None
    imaginary = sp.S.Zero
    if isinstance(equation, ReductionResult):
        reduction = equation.reduction
        imaginary = equation.imaginary
        equation = equation.equation
    if equation.kind != "ode" or equation.independent != (auxiliary.z,):
        raise SEMError("coefficient extraction requires an ODE in the auxiliary coordinate")
    if len(ansatz.effective_basis or ansatz.coefficients) > limits.max_basis:
        raise LimitError("ansatz exceeds the basis limit")
    unknowns = tuple(ansatz.coefficients if unknowns is None else unknowns)
    if len(unknowns) > limits.max_unknowns:
        raise LimitError("too many unknowns")
    if (any(not isinstance(item, sp.Symbol) for item in unknowns) or len(set(unknowns)) != len(unknowns)
            or set(unknowns).intersection({auxiliary.w, auxiliary.v, auxiliary.z})):
        raise SEMError("unknowns must be distinct parameter or coefficient symbols")
    declared = coefficient_symbols(equation, auxiliary, ansatz, branch)
    if set(unknowns) - declared:
        raise SEMError("unknowns must occur in the equation, ansatz or auxiliary branch")
    if branch and branch.stationary is not None:
        w0 = branch.stationary
        initial_conditions = (sp.Eq(auxiliary.polynomial.subs(auxiliary.w, w0), 0),)
    elif branch and branch.velocity is not None:
        initial_conditions = (sp.Eq(sp.expand(branch.velocity**2 - auxiliary.polynomial), 0),)
    else:
        initial_conditions = ()
    derivation = Derivation(auxiliary, limits=limits, stationary=branch.stationary if branch else None,
                            velocity=branch.velocity if branch else None)
    equations = []
    forms = []
    target_conditions = []
    for part in (equation.expression, imaginary):
        limits.check_expression(part)
        jet_expression, jets, indexed = jet_form(part, equation.dependent, auxiliary.z, limits)
        if jet_expression.has(auxiliary.z):
            raise UnsupportedError("coefficient extraction requires an autonomous ODE")
        substitutions = {key: derivation.derivative(ansatz.expression, j) for j, key in enumerate(jets)}
        residue = jet_expression.xreplace(substitutions)
        # Substitution can cancel a denominator that still restricts the original equation.
        target_conditions.extend(condition.xreplace(dict(zip(indexed, substitutions.values())))
                                 for condition in denominator_conditions(part))
        form = normal_form(residue, auxiliary, velocity=derivation.velocity, limits=limits)
        forms.append(form)
        if form.numerator is sp.S.NaN:
            continue
        generator = auxiliary.w
        numerator = form.numerator
        if ansatz.family == "square_root":
            # Positivity makes sqrt(s**2) equal to s when collecting coefficients.
            generator = sp.Dummy("sqrt_w", positive=True)
            numerator = numerator.subs(auxiliary.w, generator**2)
        try:
            polynomial = sp.Poly(numerator, generator, auxiliary.v, auxiliary.z)
        except sp.PolynomialError as exc:
            raise UnsupportedError("the residual is not rational in the auxiliary generators") from exc
        equations.extend(sp.factor(value) for value in polynomial.coeffs() if value != 0)
    equation_conditions = unique_conditions(equation.constraints, equation.assumptions)
    substitutions = {equation.dependent: derivation.derivative(ansatz.expression, 0)}
    for condition in equation_conditions:
        for derivative in condition.atoms(sp.Derivative):
            if derivative.expr != equation.dependent or set(derivative.variables) != {auxiliary.z}:
                raise UnsupportedError("domain restrictions must use derivatives of the same ODE field")
            substitutions[derivative] = derivation.derivative(ansatz.expression, len(derivative.variables))
    equation_conditions = tuple(condition.xreplace(substitutions) for condition in equation_conditions)
    conditions = unique_conditions(equation_conditions, ansatz.conditions,
                                   derivation.conditions, *[form.conditions for form in forms],
                                   tuple(target_conditions), initial_conditions,
                                   branch.conditions if branch is not None else ())
    fixed = declared - set(unknowns)
    return CoefficientSystem(forms[0], tuple(dict.fromkeys(equations)), unknowns,
                             tuple(sorted(fixed, key=sp.default_sort_key)), conditions,
                             equation, auxiliary, ansatz, reduction, branch)
