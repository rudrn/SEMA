"""Resource limits for one deterministic computation."""

from dataclasses import dataclass
import math

import sympy as sp

from .errors import LimitError, SEMError


@dataclass(frozen=True)
class Limits:
    max_derivative: int = 12
    max_operations: int = 20000
    max_basis: int = 24
    max_unknowns: int = 16
    timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        for value in (self.max_derivative, self.max_operations, self.max_basis, self.max_unknowns):
            if type(value) is not int or value < 0:
                raise SEMError("structural limits must be nonnegative integers")
        if (type(self.timeout_seconds) not in {int, float}
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds < 0):
            raise SEMError("timeout must be finite and nonnegative")

    def check_order(self, order: int) -> None:
        if type(order) is not int or order < 0:
            raise SEMError("derivative order must be a nonnegative integer")
        if order > self.max_derivative:
            raise LimitError(f"derivative order {order} exceeds {self.max_derivative}")

    def check_expression(self, expression: sp.Basic) -> None:
        if sp.count_ops(expression) > self.max_operations:
            raise LimitError(f"expression exceeds {self.max_operations} operations")
