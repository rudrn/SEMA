"""Verify the explicit families from Intellect_261110.pdf in the original PDEs."""

import sympy as sp

x, t, z0 = sp.symbols("x t z_0", real=True)
k = sp.Symbol("k", positive=True)
C, beta, delta, mu, sigma = sp.symbols("C beta delta mu sigma", real=True)
A, B, a, b, rho = sp.symbols("A B a b rho", real=True, nonzero=True)


def residual(
    number: int,
    u: sp.Expr,
    *,
    viscosity: sp.Expr = sp.S.Zero,
    linear: sp.Expr = sp.S.Zero,
    quadratic: sp.Expr = sp.S.Zero,
    cubic: sp.Expr = sp.S.Zero,
    nonlinear_advection: sp.Expr = sp.S.Zero,
    advection: sp.Expr = sp.S.Zero,
    dispersion: sp.Expr = sp.S.Zero,
) -> sp.Expr:
    """Differentiate in the original coordinates, including the product terms."""
    ux = u.diff(x)
    ut = u.diff(t)
    uxx = ux.diff(x)
    uxxx = uxx.diff(x)
    match number:
        case 1:
            return ut + u * ux + uxxx - viscosity * uxx
        case 2:
            return ut + u**2 * ux + uxxx - viscosity * uxx
        case 3:
            return ut + u * ux + uxxx - viscosity * uxx - linear * u - quadratic * u**2
        case 4:
            return (
                ut
                + (u + nonlinear_advection * u**2) * ux
                + uxxx
                - viscosity * uxx
                - linear * u
                - quadratic * u**2
                - cubic * u**3
            )
        case 5:
            return ut + uxx + dispersion * uxxx + uxxx.diff(x) + advection * u * ux
        case 6:
            return (
                ut
                + uxx
                + dispersion * uxxx
                + uxxx.diff(x)
                + advection * u * ux
                + quadratic * (u**2).diff(x, 2)
            )
        case 7:
            return (
                ut
                + uxx
                + dispersion * uxxx
                + uxxx.diff(x)
                + (advection * u**2 + viscosity * u) * ux
                + linear * u
                + quadratic * x * ux**2
                + cubic * (u**3).diff(x, 2)
            )
        case _:
            raise ValueError(f"Unknown equation {number}")


def check(label: str, expression: sp.Expr, expected: sp.Expr = sp.S.Zero) -> None:
    difference = sp.factor(expression - expected)
    if difference != 0:
        difference = sp.simplify(difference)
    if difference != 0:
        raise AssertionError(f"{label}: {difference}")
    print(f"{label}: verified")


def tanh(speed: sp.Expr, wave_number: sp.Expr = k) -> sp.Expr:
    return sp.tanh(wave_number * (x + speed * t) - z0)


def check_mkdv_burgers() -> None:
    phase = k * (x - k**2 * t) - z0
    check("(2), zero viscosity", residual(2, sp.sqrt(6) * k / sp.cosh(phase)))
    q = sp.Symbol("q", real=True)
    phi = sp.Symbol("phi", real=True)
    R = sp.Function("R")
    eta = sp.exp(rho * (x + 2 * rho**2 * t) - z0)
    value = eta + phi
    amplitude = sp.sqrt(3) * rho
    law = {
        R(q).diff(q, 2).subs(q, value): -(R(value) ** 3),
        R(q).diff(q, 3).subs(q, value): -3
        * R(value) ** 2
        * R(q).diff(q).subs(q, value),
    }
    # The two signs give the same proof because all PDE terms are odd in u.
    original = residual(2, amplitude * eta * R(value), viscosity=3 * rho)
    check("(2), nonzero viscosity", original.xreplace(law))
    check(
        "(2), conserved quartic for the transformed profile",
        (R(q).diff(q) ** 2 + R(q) ** 4 / 2).diff(q).subs(R(q).diff(q, 2), -(R(q) ** 3)),
    )


def main() -> None:
    for viscosity in (sp.S.Zero, 10 * k, -10 * k):
        T = tanh(8 * k**2 + viscosity**2 / 25 - C)
        wave = C - 12 * k**2 * T**2 - 12 * k * viscosity * T / 5
        check(f"(1), mu = {viscosity}", residual(1, wave, viscosity=viscosity))

    check_mkdv_burgers()

    for center in (4 * k**2, 12 * k**2):
        speed = 8 * k**2 - center
        wave = center - 12 * k**2 * tanh(speed) ** 2
        check(
            f"(3), center = {center}",
            residual(
                3, wave, viscosity=2 * beta, linear=2 * beta * speed, quadratic=beta
            ),
        )

    viscosity = 6 * C * k / B - B**2 * delta / (2 * k**2) - B / (2 * k)
    speed = 6 * C**2 * k**2 / B**2 - C * B * delta / k - C + 2 * k**2
    check(
        "(4), Riccati front",
        residual(
            4,
            C + B * tanh(speed),
            viscosity=viscosity,
            linear=delta * (C**2 - B**2),
            quadratic=-2 * C * delta,
            cubic=delta,
            nonlinear_advection=-6 * k**2 / B**2,
        ),
    )

    widths = [
        (sp.S.Zero, sp.Rational(11, 76)),
        (4, sp.S.One / 4),
        (12 / sp.sqrt(47), sp.S.One / 188),
        (16 / sp.sqrt(73), sp.S.One / 292),
    ]
    for magnitude, wave_number_squared in widths:
        wave_number = sp.sqrt(wave_number_squared)
        for dispersion in (magnitude, -magnitude) if magnitude else (magnitude,):
            speed = (
                -a * C
                + dispersion
                * (6080 * wave_number_squared - 13 * dispersion**2 + 56)
                / 608
            )
            T = tanh(speed, wave_number)
            c3 = 120 * wave_number**3 / a
            c2 = -c3 * dispersion / (8 * wave_number)
            c1 = (
                -c3
                * (608 * wave_number_squared + dispersion**2 - 16)
                / (608 * wave_number_squared)
            )
            wave = C + c1 * T + c2 * T**2 + c3 * T**3
            check(
                f"(5), sigma = {dispersion}",
                residual(5, wave, advection=a, dispersion=dispersion),
            )

    T = tanh(sigma)
    wave = (8 * k**2 - 1 - 12 * k**2 * T**2) / (2 * b)
    check(
        "(6), quadratic profile",
        residual(6, wave, advection=2 * b * sigma, dispersion=sigma, quadratic=b),
    )

    T = tanh(2 * k**2 * sigma)
    check(
        "(7), beta = 0",
        residual(
            7,
            B * T,
            advection=-6 * k**2 * sigma / B**2,
            dispersion=sigma,
            viscosity=2 * k * (1 - 2 * k**2) / B,
            cubic=-2 * k**2 / B**2,
        ),
    )
    check(
        "(7), literal beta term, stationary profile",
        residual(
            7,
            A * x,
            viscosity=mu,
            linear=-A * (mu + beta) - 6 * delta * A**2,
            quadratic=beta,
            cubic=delta,
            dispersion=sigma,
        ),
    )
    check(
        "(7), literal beta term, time-dependent profile",
        residual(
            7,
            x / sp.sqrt(12 * delta * t + C),
            viscosity=-beta,
            quadratic=beta,
            cubic=delta,
            dispersion=sigma,
        ),
    )

    expected = {
        1: sp.S.Zero,
        2: sp.S.Zero,
        3: -C * (A + beta * C),
        4: -C * (A + beta * C + delta * C**2),
        5: sp.S.Zero,
        6: sp.S.Zero,
        7: A * C,
    }
    for number, condition in expected.items():
        check(
            f"({number}), constant condition",
            residual(number, C, linear=A, quadratic=beta, cubic=delta),
            condition,
        )


if __name__ == "__main__":
    main()
