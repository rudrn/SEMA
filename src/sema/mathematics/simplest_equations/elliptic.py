from dataclasses import dataclass

import sympy as sp
from sympy.printing.latex import LatexPrinter

from .base import AuxiliaryEquation, Profile, Q


def _with_power(tex: str, exp: str | None) -> str:
    return rf"\left[{tex}\right]^{{{exp}}}" if exp else tex


class JacobiSN(sp.Function):
    nargs = 2

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            return JacobiSNPrime(*self.args)
        return super().fdiff(argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        s, m = map(printer.doprint, self.args)
        return _with_power(rf"\operatorname{{sn}}\left({s}\mid {m}\right)", exp)


class JacobiSNPrime(sp.Function):
    nargs = 2

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            q = JacobiSN(*self.args)
            return 2 * self.args[1] * q**3 - (1 + self.args[1]) * q
        return super().fdiff(argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        s, m = map(printer.doprint, self.args)
        return _with_power(rf"\operatorname{{sn}}'\left({s}\mid {m}\right)", exp)


class WeierstrassP(sp.Function):
    nargs = 3

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            return WeierstrassPPrime(*self.args)
        return super().fdiff(argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(
            r"\wp\left(" + ",".join(map(printer.doprint, self.args)) + r"\right)", exp
        )


class WeierstrassPPrime(sp.Function):
    nargs = 3

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            return 6 * WeierstrassP(*self.args) ** 2 - self.args[1] / 2
        return super().fdiff(argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(
            r"\wp'\left(" + ",".join(map(printer.doprint, self.args)) + r"\right)", exp
        )


class QuarticQ(sp.Function):
    nargs = 8

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            return QuarticQPrime(*self.args)
        return super().fdiff(argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(
            r"\mathcal{Q}\left(" + printer.doprint(self.args[0]) + r"\right)", exp
        )


class QuarticQPrime(QuarticQ):
    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            q = QuarticQ(*self.args)
            return sum(
                i * c * q ** (i - 1) / 2 for i, c in enumerate(self.args[1:6]) if i
            )
        return sp.Function.fdiff(self, argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(
            r"\mathcal{Q}'\left(" + printer.doprint(self.args[0]) + r"\right)", exp
        )


def polynomial_square(polynomial: sp.Expr) -> sp.Expr | None:
    if polynomial == 0:
        return sp.S.Zero
    coefficient, factors = sp.factor_list(polynomial, Q)
    if coefficient.is_positive is True and all(power % 2 == 0 for _, power in factors):
        return sp.sqrt(coefficient) * sp.prod(
            factor ** (power // 2) for factor, power in factors
        )
    return None


@dataclass(frozen=True)
class Jacobi(AuxiliaryEquation):
    modulus: sp.Expr | None = None

    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        s = phase - shift
        if self.modulus is None:
            polynomial = sp.Poly(self.rhs.subs(values, simultaneous=True), Q)
            if self.velocity is None and polynomial.as_expr() == Q**2 - Q**4:
                return tuple(
                    Profile(sign / sp.cosh(s), interval="sech") for sign in (1, -1)
                )
            occupied = occupied_names | {
                symbol.name
                for symbol in phase.free_symbols
                | polynomial.free_symbols
                | {shift, *values}
            }
            initial = "q_init"
            while initial in occupied:
                initial += "_"
            q0 = sp.Symbol(initial, real=True)
            radicand = polynomial.eval(q0)
            if radicand.is_positive is False:
                return ()
            if self.velocity is not None:
                speeds = (
                    self.velocity.subs(values, simultaneous=True).xreplace({Q: q0}),
                )
            else:
                speeds = (sp.sqrt(radicand), -sp.sqrt(radicand))
            return tuple(
                Profile(
                    QuarticQ(s, *(polynomial.nth(i) for i in range(5)), q0, speed),
                    (sp.Gt(radicand, 0),),
                    (),
                    "quartic",
                    polynomial.as_expr(),
                    q0,
                    speed,
                )
                for speed in speeds
            )
        m = self.modulus.subs(values, simultaneous=True)
        profiles = []
        if m.is_zero is not False:
            profiles.append(Profile(sp.sin(s), (sp.Eq(m, 0),)))
        if (m - 1).is_zero is not False:
            profiles.extend(
                (
                    Profile(sp.tanh(s), (sp.Eq(m, 1),)),
                    Profile(sp.coth(s), (sp.Eq(m, 1),), (s,)),
                )
            )
        if m.is_zero is not True and (m - 1).is_zero is not True:
            q = JacobiSN(s, m)
            profiles.append(Profile(q, (sp.Ne(m, 0), sp.Ne(m, 1))))
            if m.is_positive is not False:
                # Reciprocal symmetry gives the second real component for m>0.
                profiles.append(
                    Profile(1 / (sp.sqrt(m) * q), (sp.Gt(m, 0), sp.Ne(m, 1)), (q,))
                )
        return tuple(profiles)


@dataclass(frozen=True)
class Weierstrass(AuxiliaryEquation):
    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        s = phase - shift
        polynomial = sp.Poly(self.rhs.subs(values, simultaneous=True), Q)
        g2, g3 = -polynomial.nth(1), -polynomial.nth(0)
        discriminant = g2**3 - 27 * g3**2
        profiles = []
        if discriminant.is_zero is not True:
            profiles.append(
                Profile(
                    WeierstrassP(s, g2, g3),
                    (sp.Ne(discriminant, 0),),
                    interval="weierstrass",
                )
            )
        if discriminant.is_positive is not False and g2.is_positive is not False:
            # The three real roots, in descending order, from the depressed cubic.
            angle = sp.acos(3 * sp.sqrt(3) * g3 / g2 ** sp.Rational(3, 2)) / 3
            amplitude = sp.sqrt(g2 / 3)
            high = amplitude * sp.cos(angle)
            middle = amplitude * sp.cos(angle - 2 * sp.pi / 3)
            low = amplitude * sp.cos(angle + 2 * sp.pi / 3)
            scale = sp.sqrt(high - low)
            m = (middle - low) / (high - low)
            profiles.append(
                Profile(
                    low + (middle - low) * JacobiSN(scale * s, m) ** 2,
                    (sp.Gt(discriminant, 0), sp.Gt(g2, 0)),
                )
            )
        if discriminant.is_zero is not False:
            if g2.is_zero is not False and g3.is_zero is not False:
                profiles.append(Profile(s**-2, (sp.Eq(g2, 0), sp.Eq(g3, 0)), (s,)))
            if g2.is_positive is not False:
                e = -3 * g3 / (2 * g2)
                regular = (sp.Eq(discriminant, 0), sp.Gt(g2, 0))
                if e.is_positive is not False:
                    root = sp.sqrt(3 * e)
                    conditions = (*regular, sp.Gt(e, 0))
                    profiles.extend(
                        (
                            Profile(
                                e + 3 * e / sp.sinh(root * s) ** 2, conditions, (s,)
                            ),
                            Profile(e - 3 * e / sp.cosh(root * s) ** 2, conditions),
                        )
                    )
                if e.is_negative is not False:
                    root = sp.sqrt(-3 * e)
                    profiles.append(
                        Profile(
                            e - 3 * e / sp.sin(root * s) ** 2,
                            (*regular, sp.Lt(e, 0)),
                            (sp.sin(root * s),),
                        )
                    )
        return tuple(profiles)
