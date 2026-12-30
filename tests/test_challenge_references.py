"""Independent checks for the challenges. These witnesses are not search inputs."""

from pathlib import Path

import sympy as sp

from sema.application.contracts import ResearchRequest
from sema.mathematics.parser import parse_equation


def _residual(case, jets):
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "challenges"
        / f"{case}.json"
    )
    spec = ResearchRequest.model_validate_json(path.read_bytes()).equation
    equation = parse_equation(
        spec.expression,
        spec.dependent,
        spec.independent,
        spec.parameters,
        spec.assumptions,
        None,
    )
    return sp.cancel(
        equation.expression.xreplace(
            {
                symbol: jets[index]
                for symbol, index in equation.jets.items()
                if symbol in equation.expression.free_symbols
            }
        )
    )


def test_variable_inertia_first_integral():
    y, v, c = sp.symbols("y v C", real=True)
    h = (c - y**2 + 2 * y**6) / (1 + y**2)
    # On a monotone arc, y'' = H'(y)/2 for either sign of y'.
    residual = _residual("variable_inertia", {(0,): y, (1,): v, (2,): h.diff(y) / 2})
    assert sp.cancel(residual.subs(v**2, h)) == 0
    assert sp.cancel(h.subs(c, 1) - 2 * (y**2 - sp.S.Half) ** 2 - sp.S.Half) == 0


def test_quintic_front():
    # r=exp(2(x-ct)/sqrt(3)) is positive and the square root is real.
    r = sp.Symbol("r", positive=True)
    y = (1 + r) ** (-sp.S.Half)
    k = 2 / sp.sqrt(3)
    speed = 4 / sp.sqrt(3)
    dx = k * r * y.diff(r)
    assert (
        _residual(
            "quintic_front",
            {(0, 0): y, (0, 1): -speed * dx, (1, 0): dx, (2, 0): k * r * dx.diff(r)},
        )
        == 0
    )


def test_modified_kawahara_pulse():
    # r=tanh((x-4t/25)/sqrt(20)), |r|<1.
    r = sp.Symbol("r", real=True)
    y = 3 * (1 - r**2) / sp.sqrt(10)
    jets = {(0, 0): y}
    for i in range(1, 6):
        jets[i, 0] = sp.expand((1 - r**2) * jets[i - 1, 0].diff(r) / sp.sqrt(20))
    jets[0, 1] = -sp.Rational(4, 25) * jets[1, 0]
    assert _residual("modified_kawahara", jets) == 0


def test_modified_kawahara_parameter_map():
    """The implicit and Weierstrass branches have the same polynomial and speed."""
    k = sp.Symbol("k", positive=True)
    g2, g3, y = sp.symbols("g2 g3 y", real=True)
    a = 6 * sp.sqrt(10) * k**2
    for sign in (-1, 1):
        p = (sign * y + 1 / sp.sqrt(10)) / a
        h = sp.Poly(a**2 * (4 * p**3 - g2 * p - g3), y)
        c0, c1 = h.nth(0), h.nth(1)
        assert (
            sp.expand(
                h.as_expr()
                - c0
                - c1 * y
                - y**2 / (5 * k**2)
                - sign * sp.sqrt(10) * y**3 / (15 * k**2)
            )
            == 0
        )
        assert (
            sp.expand(
                sign * 3 * sp.sqrt(10) * c1 * k**3 / 10
                - 4 * k / 25
                + 18 * g2 * k**5
                + k / 10
            )
            == 0
        )
        assert sp.Matrix([c0, c1]).jacobian([g2, g3]).det().is_nonzero


def test_mobius_riccati_cannot_match_variable_inertia():
    """Offline exclusion of the proposal y=A Q/(Q+B) on nonconstant arcs."""
    q, y, a, b, c, A, B, C = sp.symbols("q y a b c A B C")
    # A*B=0 gives a constant or undefined profile.
    f = A * q / (q + B)
    speed = sp.cancel((f.diff(q) * (a * q**2 + b * q + c)).subs(q, B * y / (A - y)))
    assert sp.degree(speed, y) <= 2
    numerator = C - y**2 + 2 * y**6
    # Polynomial speed requires exact divisibility, hence C=1.
    assert sp.rem(numerator, 1 + y**2, y) == C - 1
    h = sp.cancel(numerator.subs(C, 1) / (1 + y**2))
    assert sp.degree(h, y) == 4 and sp.gcd(h, h.diff(y)) == 1


def test_shifted_riccati_log_derivative_reparameterization():
    q, r, a, b, c, d = sp.symbols("q r a b c d")
    old = a * q**2 + b * q + c
    shifted = a * r**2 + (b - 2 * a * d) * r + c - b * d + a * d**2
    assert sp.cancel((old / (q + d)).subs(q, r - d) - shifted / r) == 0
