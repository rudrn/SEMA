import sympy as sp

from sem_core import (EquationSpec, ReductionSpec, W, Z, build_ansatz, build_coefficient_system,
                      get_auxiliary, reduce_to_ode, solve_exact, verify_explicit)


def test_find_fisher_and_verify_original_pde():
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    equation = EquationSpec(u.diff(t)-u.diff(x, 2)-u*(1-u), (x, t), u, kind="pde")
    wave = ReductionSpec(k=1/sp.sqrt(6), omega=sp.Rational(5, 6))
    reduced = reduce_to_ode(equation, wave)
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 2)
    result = solve_exact(build_coefficient_system(reduced, auxiliary, ansatz))
    assert result.status == "solved", result
    assert any(ansatz.expression.subs(candidate.substitutions) == W**2 for candidate in result.candidates)
    assert verify_explicit(equation, (1+sp.exp(Z))**-2, wave).status == "exact_verified"
    assert verify_explicit(equation, (1+sp.exp(Z))**-1, wave).status == "rejected"
