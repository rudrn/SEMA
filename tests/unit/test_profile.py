import math

import pytest
import sympy as sp

from sem_core import (CandidateSolution, SEMError, W, Z, build_ansatz, compose_parametrization, evaluate_profile,
                      get_auxiliary, optik_auxiliary)


def test_branch_pole_and_required_numeric_initial_condition():
    auxiliary = get_auxiliary("logistic", {"k": 1})
    _regular, pole = auxiliary.solution_branches(include_stationary=False)
    assert auxiliary.evaluate(pole, (-1, 0, 1)).status == "rejected"
    assert auxiliary.evaluate(pole, (1,)).status == "evaluated"
    assert get_auxiliary("logistic").evaluate(get_auxiliary("logistic").solution_branches()[0],
                                              (1,)).status == "rejected"
    assert auxiliary.evaluate(pole, (math.inf,)).status == "rejected"


def test_real_turning_point_and_negative_radicand():
    auxiliary = get_auxiliary("weierstrass_cubic", {"a": 0, "b": -1, "c": 0, "d": 1})
    with pytest.raises(SEMError):
        auxiliary.solution_branches(initial=(0, 2))
    branch = auxiliary.solution_branches(initial=(0, 1), include_stationary=False)[0]
    assert branch.name == "initial_value"
    result = auxiliary.evaluate(branch, (0, math.pi/2, math.pi))
    assert result.status == "evaluated", result
    assert result.values == pytest.approx((1, 0, -1), abs=1e-9)


def test_parametric_branch_domain_and_numeric_inversion():
    auxiliary, branch = optik_auxiliary("optik_12", m0=2, m1=1, direction=-1,
                                        interval=sp.Interval.open(-1, 1))
    assert auxiliary.evaluate(branch, (0, 0.1)).status == "evaluated"
    assert auxiliary.evaluate(branch, (4,)).status == "rejected"
    xi = sp.Symbol("xi", real=True)
    with pytest.raises(SEMError):
        compose_parametrization(xi, xi, 1, W)
    with pytest.raises(SEMError):
        compose_parametrization(xi, xi, 2, 1)


def test_stationary_candidate_rejects_cancelled_invalid_denominator():
    auxiliary = get_auxiliary("logistic", {"k": 1})
    stationary = next(item for item in auxiliary.solution_branches() if item.stationary == 0)
    ansatz = build_ansatz(auxiliary, "polynomial", 0)
    candidate = CandidateSolution(ansatz, auxiliary, {ansatz.coefficients[0]: 1}, branch=stationary,
                                  conditions=(sp.Ne(W, 0),))
    assert evaluate_profile(candidate, (0,)).status == "rejected"


def test_optik_source_figure_parameters_have_no_real_square_root():
    with pytest.raises(SEMError):
        optik_auxiliary("optik_8", m0=-sp.Rational(11, 10), m1=4, rate=sp.Rational(1, 2))


def test_optik_tenth_degree_antiderivative_with_nonunit_mu():
    auxiliary, branch = optik_auxiliary("optik_10", m0=2, m1=1, mu=2, alpha=2)
    assert branch.parametrization.coordinate is not None
    assert auxiliary.verify_auxiliary(branch).residual == 0
    assert auxiliary.evaluate(branch, (-1, 0, 1)).status == "evaluated"


def test_optik_analytic_coordinate_and_quadrature_agree():
    auxiliary, analytic = optik_auxiliary("optik_8", m0=2, m1=1, coordinate_method="analytic")
    _, numerical = optik_auxiliary("optik_8", m0=2, m1=1, coordinate_method="quadrature")
    assert analytic.parametrization.coordinate is not None
    assert numerical.parametrization.coordinate is None
    grid = (-1, 0, 1)
    from_antiderivative = auxiliary.evaluate(analytic, grid)
    from_quadrature = auxiliary.evaluate(numerical, grid)
    assert from_antiderivative.status == from_quadrature.status == "evaluated"
    assert from_antiderivative.values == pytest.approx(from_quadrature.values, abs=1e-12)


def test_optik_uses_interior_reference_when_shift_is_outside_interval():
    auxiliary, branch = optik_auxiliary("optik_8", m0=2, m1=1, interval=sp.Interval.open(1, 2))
    assert branch.parametrization.reference == sp.Rational(3, 2)
    assert auxiliary.evaluate(branch, (0,)).status == "evaluated"
