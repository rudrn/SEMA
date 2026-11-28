from dataclasses import dataclass

import sympy as sp

from .base import Q


@dataclass(frozen=True)
class Logistic:
    id: str = "logistic"
    pole_order: int = 1
    rhs: sp.Expr = Q**2 - Q

    def derivative(self, expression: sp.Expr) -> sp.Expr:
        return sp.expand(self.rhs * expression.diff(Q))

    def profile(self, phase: sp.Expr, shift: sp.Symbol) -> sp.Expr:
        return 1 / (1 + sp.exp(phase - shift))
