from typing import Protocol

import sympy as sp

Q = sp.Dummy("Q", real=True)


class AuxiliaryEquation(Protocol):
    id: str
    pole_order: int
    rhs: sp.Expr

    def derivative(self, expression: sp.Expr) -> sp.Expr: ...
    def profile(self, phase: sp.Expr, shift: sp.Symbol) -> sp.Expr: ...
