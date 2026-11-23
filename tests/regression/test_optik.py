from dataclasses import replace

import pytest
import sympy as sp

from sem_core import (CandidateSolution, EquationSpec, Limits, ReductionSpec, Source, Z,
                      build_ansatz, build_coefficient_system, evaluate_profile, optik_auxiliary,
                      optik_branch, reduce_to_ode, solve_exact, verify_solution)
from sem_core.simplest import DOI_OPTIK


@pytest.mark.parametrize("family, expected", [
    ("optik_8", (0, -9, 26, -sp.Rational(75, 4), 4)),
    ("optik_10", (0, 5, -24, sp.Rational(123, 4), -15, sp.Rational(5, 2))),
    ("optik_12", (0, 0, -18, 45, -37, sp.Rational(25, 2), -sp.Rational(3, 2))),
])
def test_optik_source_parametrizations_and_original_ode(family, expected):
    auxiliary, branch = optik_auxiliary(family, m0=2, m1=1, alpha=2)
    assert tuple(auxiliary.parameters.values()) == expected
    assert branch.availability == "implicit_parametric"
    assert branch.parametrization.xi != Z
    assert optik_branch(auxiliary, m0=2, m1=1, alpha=2).parametrization.rate == branch.parametrization.rate
    verification = auxiliary.verify_auxiliary(branch)
    assert verification.residual == 0, verification
    assert verification.status in {"exact_verified", "conditional_exact"}, verification
    ansatz = build_ansatz(auxiliary, "affine", 1)
    candidate = CandidateSolution(ansatz, auxiliary, dict(zip(ansatz.coefficients, (0, 1))), branch=branch)
    y = sp.Function("y")(Z)
    model = EquationSpec(y.diff(Z)**2-auxiliary.polynomial.subs(auxiliary.w, y), (Z,), y, source=auxiliary.source)
    checked = verify_solution(model, candidate)
    assert checked.residual == 0, checked
    assert checked.status in {"exact_verified", "conditional_exact"}
    numeric = evaluate_profile(candidate, (-2, 0, 2))
    assert numeric.status == "evaluated", numeric
    assert numeric.values[1] == pytest.approx(float(branch.parametrization.profile.subs(branch.parametrization.xi, 0)))
    assert all(value > 0 for value in numeric.values)


def test_optik_section_seven_coefficient_system_and_complex_pde():
    auxiliary, branch = optik_auxiliary("optik_8", m0=2, m1=1)
    A, a, b, c = (auxiliary.parameters[name] for name in ("A", "a", "b", "c"))
    k, p, s = sp.S.One, sp.S.One, sp.S.One
    r, speed = -4*k*s, 2*k*p+8*k**3*s
    carrier_frequency = 3*k**4*s+6*A*k**2*s-A**2*s+k**2*p+A*p
    omega = carrier_frequency-k*speed
    expected = (
        (6*k**2*s+p-10*A*s)*a,
        (6*k**2*s+p-26*A*s)*b-6*a**2*s,
        (6*k**2*s+p-50*A*s)*c-20*a*b*s,
        -(65*a*c*s)/2-(35*b**2*s)/3,
        -31*b*c*s,
        -sp.Rational(35, 2)*c**2*s,
    )
    x, t = sp.symbols("x t", real=True)
    q = sp.Function("q")(x, t)
    coefficients = sp.symbols("a1 b1 c1 d1 e1 f1", real=True)
    expression = sp.I*q.diff(t)+p*q.diff(x, 2)+sp.I*r*q.diff(x, 3)+s*q.diff(x, 4)
    expression += sum(coef*sp.Abs(q)**(2*j)*q for j, coef in enumerate(coefficients, start=1))
    pde = EquationSpec(expression, (x, t), q, coefficients, kind="pde",
                       source=Source(DOI_OPTIK, "(87)–(99)", "9–10", "k=p1=s1=1, M0=2, M1=1",
                                     "r1=-4k·s1 and C0=2k·p1+8k³·s1; V>0"))
    reduction = ReductionSpec(kind="complex", k=k, speed=speed, omega=omega)
    reduced = reduce_to_ode(pde, reduction)
    assert reduced.imaginary == 0
    ansatz = build_ansatz(auxiliary, "affine", 1)
    identity = replace(ansatz, expression=auxiliary.w, coefficients=())
    system = build_coefficient_system(reduced, auxiliary, identity, coefficients, branch=branch)
    assert set(system.unknowns) == set(coefficients)
    result = solve_exact(system, Limits(timeout_seconds=22))
    assert result.status == "solved", result
    assert [item.substitutions for item in result.candidates] == [dict(zip(coefficients, expected))]
    assert result.verifications[0].residual == 0
