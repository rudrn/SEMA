from dataclasses import dataclass

import sympy as sp

type MultiIndex = tuple[int, ...]
type Conditions = tuple[sp.Basic, ...]


class InvalidEquation(ValueError):
    """The equation is outside the supported input grammar."""


class UnsupportedMath(ValueError):
    """The symbolic calculation exceeded the supported complexity."""


@dataclass(frozen=True)
class Equation:
    expression: sp.Expr
    coordinates: tuple[sp.Symbol, ...]
    jets: dict[sp.Symbol, MultiIndex]
    parameters: dict[str, sp.Symbol]
    conditions: Conditions
    phase: sp.Expr | None
    shift: sp.Symbol

    def profile_phase(self) -> sp.Expr:
        if self.phase is None:
            raise UnsupportedMath("no profile reduction selected")
        return self.phase


def conditions_unique(*groups: Conditions) -> Conditions:
    return tuple(
        dict.fromkeys(
            condition
            for group in groups
            for condition in group
            if condition is not sp.S.true
        )
    )


def specialize(conditions: Conditions, values: dict[sp.Symbol, sp.Expr]) -> Conditions:
    return conditions_unique(
        tuple(condition.subs(values, simultaneous=True) for condition in conditions)
    )
