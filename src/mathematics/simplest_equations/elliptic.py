from dataclasses import dataclass, replace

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


class JacobiNormal(sp.Function):
    nargs = 3

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            return JacobiNormalPrime(*self.args)
        return super().fdiff(argindex)

    def _formula(self, printer: LatexPrinter, velocity: bool) -> str:
        s, m = map(printer.doprint, self.args[:2])
        name = "cn" if self.args[2] == 0 else "dn"
        prime = "'" if velocity else ""
        return rf"\operatorname{{{name}}}{prime}\left({s}\mid {m}\right)"

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(self._formula(printer, False), exp)


class JacobiNormalPrime(JacobiNormal):
    def fdiff(self, argindex: int = 1) -> sp.Expr:
        if argindex == 1:
            q = JacobiNormal(*self.args)
            m, form = self.args[1:]
            return (
                (2 * m - 1) * q - 2 * m * q**3 if form == 0 else (2 - m) * q - 2 * q**3
            )
        return sp.Function.fdiff(self, argindex)

    def _latex(self, printer: LatexPrinter, exp: str | None = None) -> str:
        return _with_power(self._formula(printer, True), exp)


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
    nargs = (8, 9, 10, 11, 12)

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
                i * c * q ** (i - 1) / 2 for i, c in enumerate(self.args[1:-2]) if i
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


def _quadratic_profiles(polynomial: sp.Poly, phase: sp.Expr) -> tuple[Profile, ...]:
    c, b, a = (polynomial.nth(i) for i in range(3))
    if a.is_zero is True:
        if b.is_zero is False:
            return (Profile(b * phase**2 / 4 - c / b),)
        if b.is_zero is True and c.is_positive is True:
            return tuple(Profile(sign * sp.sqrt(c) * phase) for sign in (1, -1))
        return ()
    if a.is_zero is not False:
        return ()
    center = -b / (2 * a)
    offset = c - b**2 / (4 * a)
    if a.is_positive is True:
        rate = sp.sqrt(a)
        if offset.is_positive is True:
            term = sp.sqrt(offset / a) * sp.sinh(rate * phase)
        elif offset.is_negative is True:
            term = sp.sqrt(-offset / a) * sp.cosh(rate * phase)
        elif offset.is_zero is True:
            return tuple(
                Profile(center + sign * sp.exp(direction * rate * phase))
                for sign in (1, -1)
                for direction in (1, -1)
            )
        else:
            return ()
        return (Profile(center + term), Profile(center - term))
    if a.is_negative is True and offset.is_positive is True:
        term = sp.sqrt(-offset / a) * sp.cos(sp.sqrt(-a) * phase)
        return (Profile(center + term),)
    return ()


@dataclass(frozen=True)
class Jacobi(AuxiliaryEquation):
    modulus: sp.Expr | None = None
    form: str = "sn"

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
            c0, c1, c2, c3 = (polynomial.nth(i) for i in range(4))
            explicit = ()
            if (
                self.id in {"cubic", "quartic"}
                and self.velocity is None
                and polynomial.degree() <= 2
            ):
                explicit = _quadratic_profiles(polynomial, s)
            if self.id == "cubic" and c3.is_zero is not True:
                # W = c3*Q/4 + c2/12 preserves the independent variable.
                g2 = c2**2 / 12 - c1 * c3 / 4
                g3 = -(c2**3) / 216 + c1 * c2 * c3 / 48 - c0 * c3**2 / 16
                if sp.count_ops(g2) + sp.count_ops(g3) <= 36:
                    law = Weierstrass("weierstrass", 2, 4 * Q**3 - g2 * Q - g3, 3)
                    explicit = tuple(
                        Profile(
                            (4 * profile.q - c2 / 3) / c3,
                            (sp.Ne(c3, 0), *profile.conditions),
                            profile.exclusions,
                            profile.interval,
                        )
                        for profile in law.realizations(phase, shift, {})
                    )
                    if c3.is_zero is False:
                        return explicit
            quartic_profiles = ()
            if (
                self.id == "quartic"
                and polynomial.degree() == 4
                and not polynomial.free_symbols - {Q}
            ):
                # A real root lowers the degree without changing the phase.
                try:
                    roots = polynomial.ground_roots()
                except NotImplementedError:
                    roots = {}
                root = next(
                    (r for r in sorted(roots, key=roots.__getitem__) if r.is_real),
                    None,
                )
                if root is not None:
                    rhs = sum(
                        polynomial.diff((Q, j)).eval(root)
                        / sp.factorial(j)
                        * Q ** (4 - j)
                        for j in range(1, 5)
                    )
                    law = Jacobi("cubic", 2, rhs, 3)
                    quartic_profiles = tuple(
                        Profile(
                            root + 1 / profile.q,
                            profile.conditions,
                            (*profile.exclusions, profile.q),
                            profile.interval,
                        )
                        for profile in law.realizations(
                            phase, shift, {}, occupied_names=occupied_names
                        )
                        if profile.implicit_polynomial is None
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
            if polynomial.is_zero or radicand.is_positive is False:
                return ()
            if self.velocity is not None:
                speeds = (
                    self.velocity.subs(values, simultaneous=True).xreplace({Q: q0}),
                )
            else:
                speeds = (sp.sqrt(radicand), -sp.sqrt(radicand))
            return (
                explicit
                + quartic_profiles
                + tuple(
                    Profile(
                        QuarticQ(
                            s,
                            *(
                                polynomial.nth(i)
                                for i in range(max(5, int(polynomial.degree()) + 1))
                            ),
                            q0,
                            speed,
                        ),
                        (sp.Gt(radicand, 0), *((sp.Eq(c3, 0),) if explicit else ())),
                        (),
                        "quartic",
                        polynomial.as_expr(),
                        q0,
                        speed,
                    )
                    for speed in speeds
                )
            )
        m = self.modulus.subs(values, simultaneous=True)
        if self.form != "sn":
            profiles = []
            if m.is_zero is not False and self.form == "cn":
                profiles.append(Profile(sp.cos(s), (sp.Eq(m, 0),)))
            if (m - 1).is_zero is not False:
                profiles.append(Profile(1 / sp.cosh(s), (sp.Eq(m, 1),)))
            if m.is_positive is not False and (1 - m).is_positive is not False:
                form = sp.S.Zero if self.form == "cn" else sp.S.One
                profiles.append(
                    Profile(JacobiNormal(s, m, form), (sp.Gt(m, 0), sp.Lt(m, 1)))
                )
            if m.is_negative is not False or (m - 1).is_positive is not False:
                local = Jacobi(self.id, self.pole_order, self.rhs, self.velocity_weight)
                profiles.extend(
                    replace(
                        profile,
                        conditions=(
                            *profile.conditions,
                            sp.Or(sp.Lt(m, 0), sp.Gt(m, 1)),
                        ),
                    )
                    for profile in local.realizations(
                        phase, shift, values, occupied_names=occupied_names
                    )
                )
            return tuple(profiles)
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
