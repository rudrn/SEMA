from dataclasses import replace

import sympy as sp

from .base import AuxiliaryEquation, Q, V
from .elliptic import Jacobi, Weierstrass, polynomial_square
from .logistic import Logistic
from .riccati import Riccati

REGISTRY: dict[str, AuxiliaryEquation] = {
    "logistic": Logistic(),
    "riccati": Riccati("riccati", 1, 1 - Q**2),
    "jacobi": Jacobi("jacobi", 1, (1 - Q**2) * (1 - Q**2 / 2), 2, modulus=sp.S.Half),
    "weierstrass": Weierstrass("weierstrass", 2, 4 * Q**3 - 4 * Q, 3),
}


def configure(
    identity: str, parameters: dict[str, sp.Expr]
) -> tuple[AuxiliaryEquation, ...]:
    auxiliary = REGISTRY[identity]
    if identity == "riccati":
        a, b, c = (
            parameters.get(key, default)
            for key, default in (("a", -sp.S.One), ("b", sp.S.Zero), ("c", sp.S.One))
        )
        return (replace(auxiliary, rhs=a * Q**2 + b * Q + c),)
    if isinstance(auxiliary, Jacobi):
        if "p0" in parameters:
            polynomial = sum(
                parameters.get(f"p{i}", sp.S.Zero) * Q**i for i in range(5)
            )
            auxiliary = replace(auxiliary, rhs=polynomial, modulus=None)
            square = polynomial_square(polynomial)
            if square is not None:
                velocities = (square, -square) if square != 0 else (square,)
                return tuple(replace(auxiliary, velocity=value) for value in velocities)
        else:
            m = parameters.get("m", sp.S.Half)
            auxiliary = replace(auxiliary, modulus=m, rhs=(1 - Q**2) * (1 - m * Q**2))
            if (m - 1).is_zero is False:
                return (auxiliary,)
            degenerate = replace(
                auxiliary,
                modulus=sp.S.One,
                rhs=(1 - Q**2) ** 2,
                velocity=1 - Q**2,
                conditions=(sp.Eq(m, 1),),
            )
            if (m - 1).is_zero is True:
                return (degenerate,)
            return (replace(auxiliary, conditions=(sp.Ne(m, 1),)), degenerate)
        return (auxiliary,)
    if identity == "weierstrass":
        g2, g3 = parameters.get("g2", sp.Integer(4)), parameters.get("g3", sp.S.Zero)
        return (replace(auxiliary, rhs=4 * Q**3 - g2 * Q - g3),)
    return (auxiliary,)


__all__ = ["Q", "V", "REGISTRY", "AuxiliaryEquation", "configure"]
