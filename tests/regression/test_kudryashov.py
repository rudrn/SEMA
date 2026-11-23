import sympy as sp

from sem_core import (CandidateSolution, EquationSpec, Limits, ReductionSpec, Source, W, Z,
                      build_ansatz, build_coefficient_system, dominant_balance, get_auxiliary,
                      reduce_to_ode, select_ansatz_order, solve_exact, verify_solution)
from sem_core.simplest import DOI_2005, DOI_2012


def _ks(alpha, beta):
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    return EquationSpec(u.diff(t)+u*u.diff(x)+alpha*u.diff(x, 2)+beta*u.diff(x, 3)+u.diff(x, 4),
                        (x, t), u, kind="pde", source=Source(DOI_2005, "(3.1)", "1221",
                                                            "gamma=1", "real x and t"))


def test_kuramoto_sivashinsky_riccati_solitary():
    equation = _ks(1, 0)
    wave = ReductionSpec()
    auxiliary = get_auxiliary("riccati", {"a": -1, "b": 0, "c": sp.Rational(11, 76)})
    ansatz = build_ansatz(auxiliary, "polynomial", 3)
    expected = {ansatz.coefficients[0]: 0, ansatz.coefficients[1]: -sp.Rational(270, 19),
                ansatz.coefficients[2]: 0, ansatz.coefficients[3]: 120}
    branch = auxiliary.solution_branches(include_stationary=False)[0]
    candidate = CandidateSolution(ansatz, auxiliary, expected, branch=branch, reduction=wave)
    result = verify_solution(equation, candidate)
    assert result.status in {"exact_verified", "conditional_exact"}, result
    integrated = reduce_to_ode(equation, ReductionSpec(integrate=True))
    assert select_ansatz_order(dominant_balance(integrated.equation), auxiliary).order == 3
    asymptote = ansatz.expression.subs(expected).subs(W, sp.sqrt(sp.Rational(11, 76)))
    fixed_integral = reduce_to_ode(
        equation, ReductionSpec(integrate=True, integration_constant=-sp.expand(asymptote**2)/2))
    result = solve_exact(build_coefficient_system(fixed_integral, auxiliary, ansatz, branch=branch))
    assert result.status == "solved", result
    assert any(item.substitutions == expected for item in result.candidates)


def test_kuramoto_sivashinsky_jacobi_periodic():
    alpha = sp.sqrt(73)
    beta = 4*sp.sqrt(alpha)
    equation = _ks(alpha, beta)
    auxiliary = get_auxiliary("jacobi_quartic", {"a": 1, "b": 0, "c": -5, "d": 0, "g": 4})
    ansatz = build_ansatz(auxiliary, "derivative_polynomial", 3)
    coefficients = (-sp.Rational(5, 4)*beta*(-5)-alpha*beta/4, -150,
                    -sp.Rational(15, 2)*beta, 60, sp.Rational(15, 2)*beta, -60)
    branch = auxiliary.solution_branches(include_stationary=False)[0]
    assert branch.name == "jacobi_bounded_1"
    auxiliary_check = auxiliary.verify_auxiliary(branch)
    assert auxiliary_check.residual == 0, auxiliary_check
    candidate = CandidateSolution(ansatz, auxiliary, dict(zip(ansatz.coefficients, coefficients)),
                                  branch=branch, reduction=ReductionSpec())
    result = verify_solution(equation, candidate)
    assert result.status in {"exact_verified", "conditional_exact"}, result


def _seventh():
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    equation = EquationSpec(u.diff(t)+u**2*u.diff(x)-946*u.diff(x, 3)+83*u.diff(x, 5)-u.diff(x, 7),
                            (x, t), u, kind="pde", source=Source(DOI_2012, "(4.1), (4.3)–(4.8)", "2251–2252",
                                                               "k=1, beta=83, gamma=1, omega=1260 for kx-omega*t",
                                                               "real nonzero k; beta/(83 gamma)>0"))
    wave = ReductionSpec(omega=1260, integrate=True, integration_constant=sp.S.Zero)
    return equation, reduce_to_ode(equation, wave)


def test_seventh_order_from_source_verifies_and_is_found():
    equation, reduced = _seventh()
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 3)
    assert select_ansatz_order(dominant_balance(reduced.equation), auxiliary).order == 3
    expected = sp.sqrt(105)*(6-36*W**2+24*W**3)
    coefficients = tuple(sp.Poly(expected, W).nth(j) for j in range(4))
    candidate = CandidateSolution(ansatz, auxiliary, dict(zip(ansatz.coefficients, coefficients)),
                                  reduction=reduced.reduction)
    verification = verify_solution(equation, candidate)
    assert verification.status in {"exact_verified", "conditional_exact"}, verification
    system = build_coefficient_system(reduced, auxiliary, ansatz)
    result = solve_exact(system, Limits(timeout_seconds=20))
    assert result.status == "solved", result
    assert any(sp.expand(ansatz.expression.subs(item.substitutions)-expected) == 0
               for item in result.candidates)
