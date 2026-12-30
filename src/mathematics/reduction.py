import sympy as sp

from .equation import Equation, UnsupportedMath

MAX_OPERATIONS = 20_000


def bounded(expression: sp.Basic) -> None:
    if sp.count_ops(expression) > MAX_OPERATIONS:
        raise UnsupportedMath("symbolic operation count exceeds the limit")


def jet_substitutions(
    equation: Equation, jets: tuple[sp.Symbol, ...], scales: tuple[sp.Expr, ...]
) -> dict[sp.Symbol, sp.Expr]:
    return {
        jet: jets[sum(index)]
        * sp.prod(scale**order for scale, order in zip(scales, index))
        for jet, index in equation.jets.items()
    }


def reduce(equation: Equation) -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    n = max((sum(index) for index in equation.jets.values()), default=0)
    jets = tuple(sp.Dummy(f"y{i}", real=True) for i in range(n + 1))
    scales = tuple(
        equation.profile_phase().diff(coordinate) for coordinate in equation.coordinates
    )
    residual = equation.expression.xreplace(jet_substitutions(equation, jets, scales))
    bounded(residual)
    return residual, jets


def first_integral(residual: sp.Expr, jets: tuple[sp.Symbol, ...]) -> sp.Expr | None:
    """Find an autonomous polynomial primitive using the total derivative."""
    remainder = sp.expand(residual)
    primitive = sp.S.Zero
    for order in range(len(jets) - 1, 0, -1):
        highest = jets[order]
        polynomial = sp.Poly(remainder, highest)
        if polynomial.degree() > 1:
            return None
        coefficient = polynomial.coeff_monomial(highest)
        if not coefficient:
            continue
        lower = jets[order - 1]
        term = sp.Poly(coefficient, lower).integrate().as_expr()
        primitive += term
        derivative = sum(
            term.diff(left) * right
            for left, right in zip(jets[:order], jets[1 : order + 1])
        )
        remainder = sp.expand(remainder - derivative)
        bounded(remainder)
    return primitive if primitive and remainder == 0 else None


def energy_polynomial(
    equation: Equation, q: sp.Symbol
) -> tuple[sp.Expr, sp.Symbol | None]:
    """Recover y'^2=H(y) for autonomous unit-mass conservative profiles."""
    expr, jets = reduce(equation)
    if len(jets) not in (2, 3) or expr.has(*equation.coordinates):
        raise UnsupportedMath("expected an autonomous first or second order profile")
    y, dy = jets[:2]
    principal = dy**2 if len(jets) == 2 else jets[2]
    scale = expr.expand().coeff(principal)
    remainder = sp.expand(expr - scale * principal)
    if scale.is_zero is not False or scale.has(*jets) or remainder.has(*jets[1:]):
        raise UnsupportedMath("requires a provably nonzero constant leading multiplier")
    force = sp.Poly(-remainder / scale, y)
    constant = None
    if len(jets) == 3:
        name = "Cint"
        while name in equation.parameters or name in {
            s.name for s in (*equation.coordinates, equation.shift)
        }:
            name += "_"
        constant = sp.Symbol(name, real=True)
        force = force.integrate() * 2 + constant
    if force.degree() > 8:
        raise UnsupportedMath("energy degree exceeds eight")
    return force.as_expr().xreplace({y: q}), constant
