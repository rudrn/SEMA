from dataclasses import dataclass

import sympy as sp

from .base import AuxiliaryEquation, Profile, Q


@dataclass(frozen=True)
class Logistic(AuxiliaryEquation):
    id: str = "logistic"
    pole_order: int = 1
    rhs: sp.Expr = Q**2 - Q

    def normal_form(self, expression: sp.Expr) -> sp.Expr:
        if expression.is_polynomial(Q):
            return sp.expand(expression)
        return super().normal_form(expression)

    def profile(self, phase: sp.Expr, shift: sp.Symbol) -> sp.Expr:
        return 1 / (1 + sp.exp(phase - shift))

    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        return (Profile(self.profile(phase, shift)),)
