from dataclasses import dataclass

import sympy as sp

from ..equation import Conditions
from ..profiling import Profile as Timings

Q = sp.Dummy("Q", real=True)
V = sp.Dummy("V", real=True)


@dataclass(frozen=True)
class Profile:
    q: sp.Expr
    conditions: Conditions = ()
    exclusions: tuple[sp.Expr, ...] = ()
    interval: str | None = None
    implicit_polynomial: sp.Expr | None = None
    initial_value: sp.Expr | None = None
    initial_velocity: sp.Expr | None = None
    proof_initial_value: sp.Expr | None = None


@dataclass(frozen=True)
class AuxiliaryEquation:
    id: str
    pole_order: int
    rhs: sp.Expr
    velocity_weight: int = 0
    velocity: sp.Expr | None = None
    conditions: Conditions = ()

    @property
    def variables(self) -> tuple[sp.Symbol, ...]:
        return (Q, V) if self.velocity_weight and self.velocity is None else (Q,)

    @property
    def relation(self) -> sp.Equality:
        if len(self.variables) == 2:
            return sp.Eq(V**2, self.rhs, evaluate=False)
        return sp.Eq(
            V, self.velocity if self.velocity is not None else self.rhs, evaluate=False
        )

    @property
    def reduction_polynomial(self) -> sp.Expr:
        return self.rhs

    @property
    def velocity_derivative(self) -> sp.Expr:
        return self.rhs.diff(Q) / 2

    def normal_form(self, expression: sp.Expr) -> sp.Expr:
        expression = sp.cancel(expression)
        if len(self.variables) == 1:
            return expression
        numerator, denominator = expression.as_numer_denom()
        if denominator.has(V):
            raise ValueError("unexpected velocity in the denominator")
        remainder = sp.rem(numerator, V**2 - self.reduction_polynomial, V)
        return sp.cancel(remainder / denominator)

    def derivative(self, expression: sp.Expr) -> sp.Expr:
        if len(self.variables) == 1:
            velocity = self.velocity if self.velocity is not None else self.rhs
            return self.normal_form(velocity * expression.diff(Q))
        return self.normal_form(
            V * expression.diff(Q) + self.velocity_derivative * expression.diff(V)
        )

    @property
    def phase_velocity(self) -> sp.Expr:
        if len(self.variables) == 2:
            return V
        return self.velocity if self.velocity is not None else self.rhs

    def element_weight(self, power: int, prime: int, log: int) -> int:
        return max(
            power * self.pole_order + prime * (self.velocity_weight or 2) + log,
            log - power,
        )

    def custom_basis(
        self, elements: tuple[tuple[int, int, int], ...]
    ) -> tuple[tuple[sp.Expr, int], ...]:
        velocity = self.phase_velocity
        return tuple(
            (
                Q**power * velocity**prime * (velocity / Q) ** log,
                self.element_weight(power, prime, log),
            )
            for power, prime, log in elements
        )

    def independent_basis(
        self, basis: tuple[tuple[sp.Expr, int], ...]
    ) -> tuple[tuple[sp.Expr, int], ...]:
        # Eliminate only dependencies over exact rational constants. A symbolic
        # pivot could vanish on a parameter branch.
        basis = tuple(sorted(basis, key=lambda item: item[1]))
        vectors = [
            self.normal_form(term).expand().as_coefficients_dict() for term, _ in basis
        ]
        terms = sorted(set().union(*vectors), key=sp.default_sort_key)
        if not terms:
            return ()
        matrix = sp.Matrix(
            [[vector.get(term, 0) for vector in vectors] for term in terms]
        )
        return tuple(basis[i] for i in matrix.rref()[1])

    def basis(self, degree: int, family: str) -> tuple[tuple[sp.Expr, int], ...]:
        if family == "log_derivative":
            velocity = (
                V
                if len(self.variables) == 2
                else (self.velocity if self.velocity is not None else self.rhs)
            )
            return tuple(((velocity / Q) ** j, j) for j in range(degree + 1))
        polynomial = tuple(
            sorted(
                [
                    (Q**j, j * self.pole_order)
                    for j in range(degree // self.pole_order + 1)
                ]
                + [
                    (Q**j * V, j * self.pole_order + self.velocity_weight)
                    for j in range(degree // self.pole_order + 1)
                    if len(self.variables) == 2
                    and j * self.pole_order + self.velocity_weight <= degree
                ],
                key=lambda item: item[1],
            )
        )
        if family == "laurent":
            return tuple(
                sorted(
                    (*polynomial, *((Q**-j, j) for j in range(1, degree + 1))),
                    key=lambda item: item[1],
                )
            )
        if family == "mixed" and self.id != "logistic":
            return tuple(
                sorted(
                    (*polynomial, *self.basis(degree, "log_derivative")[1:]),
                    key=lambda item: item[1],
                )
            )
        if family == "elliptic_derivative" and not self.velocity_weight:
            return ((sp.S.One, 0),)
        return polynomial

    def coefficient_terms(
        self, expression: sp.Expr, *, timings: Timings | None = None
    ) -> tuple[tuple[sp.Expr, sp.Expr], ...]:
        if timings is None:
            normal = self.normal_form(expression)
        else:
            with timings.measure("symbolic_reduction"):
                normal = self.normal_form(expression)
        numerator = (
            normal.as_numer_denom()[0] if normal.as_numer_denom()[1].has(Q) else normal
        )
        polynomial = sp.Poly(numerator, *self.variables)
        if self.id == "logistic" and not expression.as_numer_denom()[1].has(Q):
            degree = max(0, polynomial.degree()) if numerator != 0 else 0
            return tuple((Q**j, polynomial.nth(j)) for j in range(degree, -1, -1))
        return tuple(
            (
                sp.prod(
                    variable**power
                    for variable, power in zip(self.variables, powers, strict=True)
                ),
                coefficient,
            )
            for powers, coefficient in polynomial.terms()
        )

    def realizations(
        self,
        phase: sp.Expr,
        shift: sp.Symbol,
        values: dict[sp.Symbol, sp.Expr],
        *,
        occupied_names: frozenset[str] = frozenset(),
    ) -> tuple[Profile, ...]:
        raise NotImplementedError

    def realized_velocity(self, profile: sp.Expr, phase: sp.Symbol) -> sp.Expr:
        return profile.diff(phase)
