import pytest
import sympy as sp

from sema.mathematics.parser import parse_equation
from sema.mathematics.search import solve_ansatz
from sema.mathematics.simplest_equations import Q, V, configure
from sema.mathematics.verification import verify


@pytest.mark.parametrize(
    ("coefficients", "count"),
    [
        ((1, 0, -1), 2),
        ((1, 2, 1), 1),
        ((1, 0, 1), 1),
        ((0, 2, 3), 2),
        ((0, 0, 3), 1),
        ((0, 0, 0), 0),
    ],
)
def test_real_riccati_regimes(coefficients, count):
    z, shift = sp.symbols("z z0", real=True)
    (auxiliary,) = configure("riccati", dict(zip("abc", map(sp.Integer, coefficients))))
    realizations = auxiliary.realizations(z, shift, {})
    assert len(realizations) == count
    for realization in realizations:
        q = realization.q
        assert sp.trigsimp(sp.simplify(q.diff(z) - auxiliary.rhs.xreplace({Q: q}))) == 0
        assert q.has(z)


@pytest.mark.parametrize(
    ("g2", "g3", "count"),
    [(0, 0, 1), (12, -8, 2), (12, 8, 1)],
)
def test_weierstrass_degenerate_real_profiles(g2, g3, count):
    z, shift = sp.symbols("z z0", real=True)
    (auxiliary,) = configure(
        "weierstrass", {"g2": sp.Integer(g2), "g3": sp.Integer(g3)}
    )
    realizations = auxiliary.realizations(z, shift, {})
    assert len(realizations) == count
    for realization in realizations:
        q = realization.q
        assert sp.trigsimp(sp.simplify(q.diff(z) ** 2 - (4 * q**3 - g2 * q - g3))) == 0


def test_weight_two_jacobi_ansatz_uses_the_velocity():
    (harmonic,) = configure("jacobi", {"m": sp.S.Zero})
    equation = parse_equation("y2+y", "y", ["z"], [], [], None)
    result = solve_ansatz(equation, harmonic, 2, [])
    assert any(
        candidate["polynomial"].has(V)
        and candidate["verification"]["status"] == "verified"
        for candidate in result["candidates"]
    )
    assert any(
        term["monomial"] == V and term["weight"] == 2 for term in result["basis"]
    )

    (elliptic,) = configure("jacobi", {})
    equation = parse_equation(
        "4*y2**2-24*y*y2+27*y**2-72*y**4", "y", ["z"], [], [], None
    )
    assert verify(equation, V, elliptic, {}).status == "verified"
    assert any(
        item["polynomial"] == V and item["verification"]["status"] == "verified"
        for item in solve_ansatz(equation, elliptic, 2, [])["candidates"]
    )
    assert elliptic.derivative(V**2 - elliptic.rhs) == 0


def test_symbolic_jacobi_modulus_keeps_the_degenerate_graph():
    equation = parse_equation("y1+y**2-1", "y", ["z"], ["m"], ["m==1"], None)
    m = equation.parameters["m"]
    regular, degenerate = configure("jacobi", {"m": m})
    assert solve_ansatz(equation, regular, 1, [])["status"] != "verified"
    solution = solve_ansatz(equation, degenerate, 1, [])
    assert solution["status"] == "verified"
    assert any(
        candidate["profile"].has(sp.tanh)
        and candidate["verification"]["status"] == "verified"
        for candidate in solution["candidates"]
    )


def test_square_quartic_branches_and_real_initial_data():
    auxiliary = configure(
        "jacobi", {"p0": sp.S.One, "p2": sp.Integer(-2), "p4": sp.S.One}
    )
    assert len(auxiliary) == 2
    equation = parse_equation("y1-y**2+1", "y", ["z"], [], [], None)
    for component in auxiliary:
        result = solve_ansatz(equation, component, 1, [])
        assert result["status"] == "verified"
        for candidate in result["candidates"]:
            definition = candidate["implicit_auxiliary"]
            initial = definition["initial_value"]
            speed = definition["initial_velocity"]
            assert (
                sp.expand(speed**2 - definition["polynomial"].xreplace({Q: initial}))
                == 0
            )
            proof = candidate["verification"]
            assert proof["residual"] == 0
            assert any(
                condition.subs(initial, 1) is sp.S.false
                for condition in proof["conditions"]
            )


def test_quartic_without_real_motion_cannot_verify():
    (auxiliary,) = configure("jacobi", {"p0": sp.S.NegativeOne, "p4": sp.S.NegativeOne})
    equation = parse_equation("y2+2*y**3", "y", ["z"], [], [], None)
    result = solve_ansatz(equation, auxiliary, 1, [])
    assert result["status"] != "verified"
    assert "no real nonconstant auxiliary profile" in [
        item["reason"] for item in result["branch_failures"]
    ]


def test_rational_ansatz_that_reduces_to_constant_is_rejected():
    (auxiliary,) = configure("riccati", {"a": sp.S.Zero, "b": sp.S.One, "c": sp.S.Zero})
    equation = parse_equation("y1", "y", ["z"], [], [], None)
    result = solve_ansatz(equation, auxiliary, 1, [], "log_derivative")
    assert result["status"] != "verified"


def test_implicit_initial_value_cannot_alias_an_original_coordinate():
    (auxiliary,) = configure("jacobi", {"p0": sp.S.One, "p4": sp.S.One})
    equation = parse_equation("y2-2*y**3", "y", ["q_init"], [], [], None)
    (coordinate,) = equation.coordinates
    result = solve_ansatz(equation, auxiliary, 1, [])
    assert result["status"] == "verified"
    for candidate in result["candidates"]:
        assert candidate["implicit_auxiliary"]["initial_value"] != coordinate
        y = candidate["profile"]
        assert sp.expand(y.diff(coordinate, 2) - 2 * y**3) == 0
