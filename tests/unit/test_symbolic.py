from dataclasses import replace

import pytest
import sympy as sp

from sem_core import (AuxiliaryBranch, CandidateSolution, EquationSpec, LimitError, Limits, ReductionSpec,
                      SEMError, UnsupportedError, V, W, Z, build_ansatz, build_coefficient_system,
                      differentiate, dominant_balance, get_auxiliary, normal_form, reduce_to_ode,
                      select_ansatz_order, solve_exact, verify_solution)
from sem_core.symbolic.reduction import substitute_field


def test_direct_logistic_differentiation_through_order_six():
    k, z0 = sp.symbols("k z0", real=True)
    auxiliary = get_auxiliary("logistic", {"k": k})
    Q = 1/(1+sp.exp(k*(Z-z0)))
    expression = 2-W+3*W**2
    for order in range(7):
        direct = sp.diff(expression.subs(W, Q), Z, order)
        calculated = differentiate(expression, auxiliary, order).subs(W, Q)
        assert sp.cancel(calculated-direct) == 0


def test_squared_reduction_leibniz_and_stationary_branches():
    auxiliary = get_auxiliary("jacobi_quartic", {"a": 1, "b": -2, "c": 0, "d": 2, "g": -1})
    assert auxiliary.polynomial == W**4-2*W**3+2*W-1
    assert auxiliary.validate().repeated_roots == (1,)
    assert normal_form(V**4 + W*V**3, auxiliary).expression == sp.expand(
        auxiliary.polynomial**2+W*V*auxiliary.polynomial)
    first, second = W**2+V, W*V*Z
    asserted = differentiate(first, auxiliary)*second+first*differentiate(second, auxiliary)
    assert normal_form(differentiate(first*second, auxiliary)-asserted, auxiliary).expression == 0
    simple = get_auxiliary("weierstrass_cubic", {"a": 4, "b": 0, "c": -4, "d": 0})
    stationary = next(branch for branch in simple.solution_branches() if branch.stationary == 0)
    assert simple.verify_auxiliary(stationary).residual == 0
    assert differentiate(W, simple, 2, branch=stationary) == 0
    assert differentiate(W, simple, 2).subs(W, 0) == -2


def test_rational_domain_is_kept_through_cancellation():
    auxiliary = get_auxiliary("riccati", {"a": 1, "b": 0, "c": -1})
    canceled = sp.Mul(W, sp.Pow(W, -1, evaluate=False), evaluate=False)
    form = normal_form(canceled, auxiliary)
    assert form.expression == 1
    assert form.conditions == (sp.Ne(W, 0),)
    x = sp.Function("u")(Z)
    system = build_coefficient_system(EquationSpec(x.diff(Z), (Z,), x),
                                      auxiliary, build_ansatz(auxiliary, "riccati_extended", 1))
    assert sp.Ne(W, 0) in system.constraints


def test_fixed_square_branch_and_degenerate_degree():
    auxiliary = get_auxiliary("weierstrass_cubic", {"a": 0, "b": 1, "c": 2, "d": 1})
    assert auxiliary.validate().degenerate
    plus, minus = auxiliary.solution_branches(include_stationary=False)
    assert {plus.velocity, minus.velocity} == {W+1, -W-1}
    assert normal_form(V-W-1, auxiliary).expression == V-W-1
    assert normal_form(V-W-1, auxiliary, velocity=plus.velocity).expression == 0
    u = sp.Function("u")(Z)
    expression = build_ansatz(auxiliary, "polynomial", 1)
    equation = EquationSpec(u.diff(Z)-u-1, (Z,), u)
    candidate = CandidateSolution(expression, auxiliary, dict(zip(expression.coefficients, (0, 1))), branch=plus)
    assert verify_solution(equation, candidate).status == "conditional_exact"


def test_differential_and_phase_reduction_against_direct_chain_rule():
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    pde = EquationSpec(u.diff(x, t, t)+u.diff(x, x, t), (x, t), u, kind="pde")
    result = reduce_to_ode(pde, ReductionSpec(k=2, omega=3, integrate=True))
    y = result.equation.dependent
    assert result.first_integral == 6*y.diff(Z, 2)
    assert result.equation.expression == 6*y.diff(Z, 2)+result.reduction.integration_constant
    with pytest.raises(SEMError):
        reduce_to_ode(pde, ReductionSpec(k=0))
    partial = EquationSpec(u.diff(t)+u**2, (x, t), u, kind="pde")
    with pytest.raises(UnsupportedError):
        reduce_to_ode(partial, ReductionSpec(omega=1, integrate=True))

    complex_pde = EquationSpec(sp.I*u.diff(t)+u.diff(x, 2)-sp.I*u.diff(x, 3)+u.diff(x, 4)
                               +u.diff(x, t)+sp.Abs(u)**2*u, (x, t), u, kind="pde")
    wave = ReductionSpec(kind="complex", k=2, omega=3, speed=5)
    reduced = reduce_to_ode(complex_pde, wave)
    profile = Z**2+1
    exact = substitute_field(complex_pde, (reduced.coordinate**2+1)*sp.exp(sp.I*reduced.phase))
    envelope = (reduced.equation.expression+sp.I*reduced.imaginary).subs(reduced.equation.dependent, profile).doit()
    expected = envelope.subs(Z, reduced.coordinate)*sp.exp(sp.I*reduced.phase)
    assert sp.simplify(exact-expected) == 0


def test_dominant_balance_fisher_fractional_and_degenerate_parameters():
    u = sp.Function("u")(Z)
    fisher = EquationSpec(u.diff(Z, 2)/6+5*u.diff(Z)/6+u*(1-u), (Z,), u)
    auxiliary = get_auxiliary("logistic", {"k": 1})
    assert select_ansatz_order(dominant_balance(fisher), auxiliary).order == 2
    fractional = EquationSpec(u.diff(Z)+u**3, (Z,), u)
    balances = dominant_balance(fractional)
    assert {item.exponent for item in balances} == {-sp.Rational(1, 2)}
    assert select_ansatz_order(balances, auxiliary).order is None
    a = sp.Symbol("a", real=True)
    switched = EquationSpec(a*u.diff(Z, 3)+u.diff(Z, 2)+u**2, (Z,), u, (a,))
    results = dominant_balance(switched)
    assert any(item.exponent == -3 and sp.Ne(a, 0) in item.conditions for item in results)
    assert any(item.exponent == -2 and sp.Eq(a, 0) in item.conditions for item in results)


def test_explicit_unknowns_fixed_parameter_and_time_budget():
    u = sp.Function("u")(Z)
    parameter = sp.Symbol("b", real=True)
    equation = EquationSpec(parameter*u-1, (Z,), u, (parameter,))
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 0)
    system = build_coefficient_system(equation, auxiliary, ansatz, ansatz.coefficients)
    assert system.fixed_parameters == (parameter,)
    assert solve_exact(system, Limits(timeout_seconds=0)).status == "timeout"
    assert solve_exact(system, Limits(timeout_seconds=0.00001)).status == "timeout"
    result = solve_exact(system)
    assert result.status == "solved", result
    assert result.candidates[0].substitutions == {ansatz.coefficients[0]: 1/parameter}
    assert sp.Ne(parameter, 0) in result.verifications[0].conditions
    with pytest.raises(LimitError):
        differentiate(W, auxiliary, 5, limits=Limits(max_derivative=4))
    with pytest.raises(SEMError):
        build_coefficient_system(equation, auxiliary, ansatz, (sp.Symbol("unlisted"),))
    with pytest.raises(SEMError):
        EquationSpec(u.diff(Z)+parameter, (Z,), u)


def test_independent_verification_checks_original_and_auxiliary_identity():
    u = sp.Function("u")(Z)
    target = EquationSpec(u.diff(Z)-u**2+u, (Z,), u)
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 1)
    coefficients = dict(zip(ansatz.coefficients, (0, 1)))
    candidate = CandidateSolution(ansatz, auxiliary, coefficients)
    assert verify_solution(target, candidate).residual == 0
    assert verify_solution(replace(target, expression=target.expression+1), candidate).status == "rejected"
    wrong = replace(candidate, branch=AuxiliaryBranch("wrong", "explicit", sp.exp(Z)))
    result = verify_solution(target, wrong)
    assert result.residual != 0 and result.status not in {"exact_verified", "conditional_exact"}


def test_equal_power_monomials_can_balance_with_free_amplitude():
    u = sp.Function("u")(Z)
    equation = EquationSpec(u*u.diff(Z, 2)-2*u.diff(Z)**2, (Z,), u)
    balance, = dominant_balance(equation)
    assert balance.exponent == -1
    amplitude, = balance.amplitudes
    assert amplitude.is_nonzero and balance.leading_equation == 0


def test_cubic_weierstrass_normalization_and_explicit_pole_domain():
    from sem_core.simplest import weierstrass_invariants

    auxiliary = get_auxiliary("weierstrass_cubic", {"a": 4, "b": 0, "c": -4, "d": 0})
    assert weierstrass_invariants(auxiliary) == (4, 0)
    bounded, pole = auxiliary.solution_branches(include_stationary=False)
    assert auxiliary.verify_auxiliary(bounded).residual == 0
    assert auxiliary.verify_auxiliary(pole).residual == 0
    assert auxiliary.evaluate(pole, (0,)).status == "rejected"
    assert auxiliary.evaluate(pole, (1,)).status == "evaluated"


def test_verification_preserves_target_denominator_even_when_parameter_vanishes():
    from sem_core import verify_explicit

    u = sp.Function("u")(Z)
    b = sp.Symbol("b", real=True)
    ratio = sp.Mul(b, sp.Pow(u, -1, evaluate=False), evaluate=False)
    model = EquationSpec(ratio, (Z,), u, (b,))
    assert verify_explicit(model, 0, values={b: 0}).status == "rejected"
    assert verify_explicit(model, 1, values={b: 0}).status == "exact_verified"


def test_generic_solver_does_not_rule_out_specialization_of_fixed_parameter():
    u = sp.Function("u")(Z)
    b = sp.Symbol("b", real=True)
    equation = EquationSpec(b*u, (Z,), u, (b,), constraints=(sp.Ne(u, 0),))
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 0)
    system = build_coefficient_system(equation, auxiliary, ansatz)
    assert solve_exact(system).status == "inconclusive"
