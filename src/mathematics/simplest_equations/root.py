from dataclasses import dataclass

import sympy as sp

from .base import AuxiliaryEquation, Profile, Q, V
from .elliptic import QuarticQ


@dataclass(frozen=True)
class RootAuxiliary(AuxiliaryEquation):
    """Use R=Q_aux**(1/n) on a real local interval where Q_aux>0."""

    root_degree: int = 2

    @classmethod
    def from_law(cls, auxiliary: AuxiliaryEquation, degree: int) -> "RootAuxiliary":
        return cls(
            auxiliary.id,
            auxiliary.pole_order,
            auxiliary.rhs,
            auxiliary.velocity_weight,
            auxiliary.velocity,
            auxiliary.conditions,
            degree,
        )

    @property
    def relation(self) -> sp.Equality:
        return sp.Eq(
            V**2 if len(self.variables) == 2 else V,
            self.rhs.xreplace({Q: Q**self.root_degree})
            if self.velocity is None
            else self.velocity.xreplace({Q: Q**self.root_degree}),
            evaluate=False,
        )

    @property
    def reduction_polynomial(self) -> sp.Expr:
        return self.rhs.xreplace({Q: Q**self.root_degree})

    @property
    def velocity_derivative(self) -> sp.Expr:
        return (self.rhs.diff(Q) / 2).xreplace({Q: Q**self.root_degree})

    def derivative(self, expression: sp.Expr) -> sp.Expr:
        power = Q**self.root_degree
        speed = self.phase_velocity.xreplace({Q: power})
        derivative = speed * expression.diff(Q) / power.diff(Q)
        if len(self.variables) == 2:
            derivative += self.velocity_derivative * expression.diff(V)
        return self.normal_form(derivative)

    def basis(self, degree: int, family: str) -> tuple[tuple[sp.Expr, int], ...]:
        return tuple(
            (Q**i, i * self.pole_order) for i in range(degree // self.pole_order + 1)
        )

    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        rhs = self.rhs.subs(values, simultaneous=True)
        velocity = self.velocity
        if len(self.variables) == 1:
            velocity = self.phase_velocity.subs(values, simultaneous=True)
            rhs = velocity**2
        polynomial = sp.Poly(rhs, Q)
        if polynomial.degree() > 4:
            return ()
        name = "q_init"
        occupied = occupied_names | {
            item.name for item in set(values) | rhs.free_symbols
        }
        while name in occupied:
            name += "_"
        initial = sp.Symbol(name, real=True)
        radicand = polynomial.eval(initial)
        speeds = (
            (sp.sqrt(radicand), -sp.sqrt(radicand))
            if velocity is None
            else (velocity.xreplace({Q: initial}),)
        )
        root = sp.Rational(1, self.root_degree)
        return tuple(
            Profile(
                QuarticQ(
                    phase - shift,
                    *(polynomial.nth(i) for i in range(5)),
                    initial,
                    speed,
                )
                ** root,
                (sp.Gt(initial, 0), sp.Gt(radicand, 0)),
                (),
                "quartic",
                polynomial.as_expr(),
                initial,
                speed,
                initial**root,
            )
            for speed in speeds
        )

    def realized_velocity(self, profile: sp.Expr, phase: sp.Symbol) -> sp.Expr:
        return (profile**self.root_degree).diff(phase)
