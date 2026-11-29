import pytest
import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import EquationSpec
from sema.mathematics.balance import dominant_balances
from sema.mathematics.parser import parse_equation
from sema.mathematics.search import solve_ansatz
from sema.mathematics.simplest_equations import REGISTRY, Q
from sema.mathematics.verification import verify

LOGISTIC = REGISTRY["logistic"]


@pytest.mark.parametrize(
    "expression",
    [
        "y/(y+1)",
        "y/(1-1)",
        "f(y)",
        "y.real",
        "y**100",
        "y9",
        "1.5*y",
        "y**8*y",
        "p*y",
        "True",
        "(1/2)**8**8",
    ],
)
def test_parser_rejects_invalid_equations(expression):
    with pytest.raises(ValidationError):
        EquationSpec(
            kind="ode", dependent="y", independent=["z"], expression=expression
        )


def test_fisher_exact_identity_for_original_pde():
    equation = parse_equation(
        "uxx+u*(1-u)-ut", "u", ["x", "t"], [], [], ("6**(-1/2)", "-5/6")
    )
    assert any(
        balance.pole_order == 2 and balance.amplitude == 1
        for balance in dominant_balances(equation)
    )
    result = solve_ansatz(equation, LOGISTIC, 2, [])
    solution = next(item for item in result["candidates"] if item["polynomial"] == Q**2)
    expected = LOGISTIC.profile(equation.phase, equation.shift) ** 2
    assert sp.simplify(solution["profile"] - expected) == 0
    assert solution["verification"]["status"] == "verified"
    assert solution["verification"]["residual"] == 0
    assert verify(equation, 2 * Q**2, LOGISTIC, {}).status == "rejected"


@pytest.mark.parametrize(
    ("assumptions", "eligible", "excluded"),
    [(["k>0"], 2, 1), (["k==0", "omega!=0"], 1, 2)],
)
def test_fisher_dominant_balances_respect_phase_assumptions(
    assumptions, eligible, excluded
):
    equation = parse_equation(
        "uxx+u*(1-u)-ut", "u", ["x", "t"], ["k", "omega"], assumptions, ("k", "omega")
    )
    balances = dominant_balances(equation, include_excluded=True)
    assert [
        (branch.pole_order, branch.status)
        for branch in balances
        if branch.status != "excluded"
    ] == [(eligible, "compatible")]
    assert any(
        branch.pole_order == excluded and branch.status == "excluded"
        for branch in balances
    )
    assert {branch.pole_order for branch in dominant_balances(equation)} == {eligible}


def test_logistic_ode_and_constant_only_search():
    equation = parse_equation("y2 + y1 - 2*y**2*(y-1)", "y", ["z"], [], [], None)
    assert any(balance.pole_order == 1 for balance in dominant_balances(equation))
    assert any(
        item["polynomial"] == Q and item["verification"]["status"] == "verified"
        for item in solve_ansatz(equation, LOGISTIC, 1, [])["candidates"]
    )
    equation = parse_equation("y", "y", ["z"], [], [], None)
    assert not solve_ansatz(equation, LOGISTIC, 1, [])["candidates"]
    assert solve_ansatz(equation, LOGISTIC, 0, [])["candidates"][0]["polynomial"] == 0


def test_domain_survives_cancellation_and_invalid_specialization():
    equation = parse_equation("a*(y1-y**2+y)/a", "y", ["z"], ["a"], [], None)
    a = equation.parameters["a"]
    result = verify(equation, Q, LOGISTIC, {})
    assert result.status == "verified"
    assert sp.Ne(a, 0) in result.conditions
    assert verify(equation, Q, LOGISTIC, {a: sp.S.Zero}).status == "rejected"


def test_parameter_pivot_keeps_zero_branch():
    equation = parse_equation("p*(y-1)", "y", ["z"], ["p"], [], None)
    p = equation.parameters["p"]
    result = solve_ansatz(equation, LOGISTIC, 0, [])
    confirmed = [
        item
        for item in result["candidates"]
        if item["verification"]["status"] == "verified"
    ]
    assert any(item["polynomial"] == 1 for item in confirmed)
    assert any(sp.Eq(p, 0) in item["verification"]["conditions"] for item in confirmed)


def test_parameters_solved_only_when_authorized():
    equation = parse_equation("y1 - y**2 + speed*y", "y", ["z"], ["speed"], [], None)
    parameter = equation.parameters["speed"]
    for solve_for in ([], ["speed"]):
        result = solve_ansatz(equation, LOGISTIC, 1, solve_for)
        branches = [
            item
            for item in result["candidates"]
            if item["verification"]["status"] == "verified"
        ]
        if solve_for:
            assert any(
                sp.Eq(parameter, 1) in item["parameter_relations"] for item in branches
            )
        else:
            assert all(not item["parameter_relations"] for item in branches)
            assert any(
                any(
                    condition.subs(parameter, 2) is sp.S.false
                    for condition in item["verification"]["conditions"]
                )
                for item in branches
            )


def test_identical_weight_monomials_can_determine_a_pole():
    equation = parse_equation("y*y2-2*y1**2", "y", ["z"], [], [], None)
    assert any(balance.pole_order == 1 for balance in dominant_balances(equation))


def test_nonlinear_pivot_keeps_lower_degree_branch():
    equation = parse_equation("p*y**2+y-1", "y", ["z"], ["p"], [], None)
    p = equation.parameters["p"]
    result = solve_ansatz(equation, LOGISTIC, 0, [])
    assert any(
        item["polynomial"] == 1
        and item["verification"]["status"] == "verified"
        and sp.Eq(p, 0) in item["verification"]["conditions"]
        for item in result["candidates"]
    )


def test_mixed_derivative_in_both_spellings():
    equation = parse_equation(
        "uxt + utx + 4*u**2*(u-1) - 2*ux", "u", ["x", "t"], [], [], ("1", "-1")
    )
    assert verify(equation, Q, LOGISTIC, {}).status == "verified"


def test_exact_witness_for_a_narrow_real_interval():
    equation = parse_equation("y/a", "y", ["z"], ["a"], ["a>100", "a<101"], None)
    assert verify(equation, sp.S.Zero, LOGISTIC, {}).status == "verified"


def test_explicit_auxiliary_profile_satisfies_its_law():
    z, z0 = sp.symbols("z z0", real=True)
    profile = LOGISTIC.profile(z, z0)
    assert sp.simplify(profile.diff(z) - LOGISTIC.rhs.xreplace({Q: profile})) == 0


def test_report_ast_roundtrip_keeps_exact_coefficients_and_symbol_assumptions():
    from sema.utils.serialization import decode, encode

    p = sp.Symbol("p", positive=True)
    structure = encode(p / 3 + sp.sqrt(6))
    restored = decode(structure)
    assert next(iter(restored.free_symbols)).is_positive is True
    assert sp.simplify(restored - p / 3 - sp.sqrt(6)) == 0
    with pytest.raises(ValueError):
        decode({"op": "unknown", "args": []})
