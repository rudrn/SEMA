from dataclasses import dataclass

import sympy as sp

from .base import AuxiliaryEquation, Profile, Q


@dataclass(frozen=True)
class Riccati(AuxiliaryEquation):
    def element_weight(self, power: int, prime: int, log: int) -> int:
        # In a linear degeneration Q' = b Q + c, Q' has polynomial
        # degree at most one. Count possible poles at Q=0 separately.
        if self.rhs.expand().coeff(Q, 2).is_zero is True:
            return max(power + prime, log - power)
        return super().element_weight(power, prime, log)

    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        s = phase - shift
        rhs = self.rhs.subs(values, simultaneous=True)
        polynomial = sp.Poly(rhs, Q)
        c, b, a = (polynomial.nth(i) for i in range(3))
        discriminant = b**2 - 4 * a * c
        profiles = []
        if a.is_zero is not True:
            center = -b / (2 * a)
            nonzero = sp.Ne(a, 0)
            if discriminant.is_positive is not False:
                root = sp.sqrt(discriminant)
                conditions = (nonzero, sp.Gt(discriminant, 0))
                profiles.extend(
                    (
                        Profile(
                            center - root * sp.tanh(root * s / 2) / (2 * a), conditions
                        ),
                        Profile(
                            center - root * sp.coth(root * s / 2) / (2 * a),
                            conditions,
                            (s,),
                        ),
                    )
                )
            if discriminant.is_negative is not False:
                root = sp.sqrt(-discriminant)
                profiles.append(
                    Profile(
                        center + root * sp.tan(root * s / 2) / (2 * a),
                        (nonzero, sp.Lt(discriminant, 0)),
                        (sp.cos(root * s / 2),),
                    )
                )
            if discriminant.is_zero is not False:
                profiles.append(
                    Profile(
                        center - 1 / (a * s),
                        (nonzero, sp.Eq(discriminant, 0)),
                        (s,),
                    )
                )
        if a.is_zero is not False:
            if b.is_zero is not True:
                profiles.extend(
                    Profile(
                        -c / b + direction * sp.exp(b * s), (sp.Eq(a, 0), sp.Ne(b, 0))
                    )
                    for direction in (1, -1)
                )
            if b.is_zero is not False and c.is_zero is not True:
                profiles.append(Profile(c * s, (sp.Eq(a, 0), sp.Eq(b, 0), sp.Ne(c, 0))))
        return tuple(profiles)
