"""Derive the parameter branches of (4), (6), and (7) from their residuals."""

import sympy as sp
from verify_solutions import B, C, beta, delta, mu, residual, sigma, tanh, x

T, s, alpha, a, nu, b = sp.symbols("T s alpha a nu b", real=True)
D = sp.Symbol("D", real=True, nonzero=True)


def polynomial(number: int, wave: sp.Expr, **parameters: sp.Expr) -> sp.Poly:
    """Differentiate the wave in the original coordinates and collect monomials."""
    phase = tanh(s)
    expression = residual(number, wave.xreplace({T: phase}), **parameters)
    return sp.Poly(expression.xreplace({phase: T}), T, x)


def reduced(expression: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    return sp.factor(expression.subs(values, simultaneous=True))


def display(equations: list[sp.Expr]) -> None:
    rows = r",\\ ".join(sp.latex(equation) for equation in equations)
    print("$$\n" + r"\begin{gathered}" + rows + r"\end{gathered}" + "\n$$\n")


def eliminate(
    system: sp.Poly,
    stages: list[tuple[list[sp.Expr], tuple[sp.Symbol, ...]]],
) -> None:
    values: dict[sp.Symbol, sp.Expr] = {}
    for monomials, unknowns in stages:
        equations = [reduced(system.coeff_monomial(term), values) for term in monomials]
        display(
            [
                sp.Eq(sp.Symbol(f"p_{{{sp.latex(term)}}}"), equation, evaluate=False)
                for term, equation in zip(monomials, equations, strict=True)
            ]
        )
        assignments = sp.solve(equations, unknowns, dict=True)
        if len(assignments) != 1 or set(assignments[0]) != set(unknowns):
            raise ValueError(f"Expected one complete assignment for {unknowns}")
        assigned = {
            symbol: sp.factor(value) for symbol, value in assignments[0].items()
        }
        values.update(assigned)
        display(
            [sp.Eq(symbol, value, evaluate=False) for symbol, value in assigned.items()]
        )
    if any(reduced(coefficient, values) != 0 for coefficient in system.coeffs()):
        raise AssertionError("The derived relations leave a nonzero PDE residual")
    print("All coefficients of the original PDE residual vanish on this branch.\n")


def main() -> None:
    print("# Symbolic parameter elimination for equations (4), (6), and (7)\n")
    print(
        "Let $z=k(x+s t)-z_0$, $T=\\tanh z$ and $k>0$. "
        "Each $p_m$ is the coefficient of the monomial $m$ in the PDE residual "
        "after the preceding substitutions. Set each displayed coefficient to zero. "
        "The profile coefficients and all PDE parameters start as symbols. "
        "The residual was computed by differentiating in $x,t$.\n"
    )

    print("## (4) Affine Riccati profile\n\nUse $u=C+BT$ with $B\\ne0$.\n")
    system = polynomial(
        4,
        C + B * T,
        viscosity=mu,
        linear=alpha,
        quadratic=beta,
        cubic=delta,
        nonlinear_advection=nu,
    )
    eliminate(
        system,
        [([T**4], (nu,)), ([T**3], (mu,)), ([T**2, T, sp.S.One], (s, alpha, beta))],
    )

    print(
        "## (6) Even quadratic Riccati profile\n\n"
        "Use $u=C+DT^2$ with $D\\ne0$. The leading equation forces $b\\ne0$ "
        "on this branch because $k>0$.\n"
    )
    system = polynomial(6, C + D * T**2, advection=a, dispersion=sigma, quadratic=b)
    eliminate(system, [([T**6], (D,)), ([T**5], (a,)), ([T**4], (C,)), ([T**3], (s,))])

    print(
        "## (7) Centered Riccati profile\n\nUse $u=BT$ with $B\\ne0$ and read "
        "the printed term as $\\beta x u_x^2$. For $s\\ne0$, $x$ and $T$ vary "
        "independently, so coefficient matching forces $\\beta=0$. "
        "The resulting residual identity also holds in the stationary limit.\n"
    )
    system = polynomial(
        7,
        B * T,
        advection=a,
        dispersion=sigma,
        viscosity=mu,
        linear=alpha,
        quadratic=beta,
        cubic=delta,
    )
    eliminate(
        system,
        [
            ([x * T**4], (beta,)),
            ([T**5], (delta,)),
            ([T**4], (a,)),
            ([T**3], (mu,)),
            ([T**2], (s,)),
            ([T], (alpha,)),
        ],
    )


if __name__ == "__main__":
    main()
