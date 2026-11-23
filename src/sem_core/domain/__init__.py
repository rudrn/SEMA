"""Typed contracts shared by the symbolic core and its callers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Mapping

import sympy as sp
from sympy.core.function import AppliedUndef

Status = Literal["exact_verified", "conditional_exact", "rejected", "inconclusive", "timeout", "unsupported"]
Availability = Literal["explicit", "implicit_parametric", "numerical_only", "unsupported"]
Conditions = tuple[sp.Basic, ...]

W, V, Z = sp.symbols("w v z", real=True)


class SEMError(ValueError):
    """Invalid input or a mathematical precondition that failed."""


class LimitError(SEMError):
    """The requested operation exceeds a configured structural limit."""


class UnsupportedError(SEMError):
    """The operation has no implementation for the specified input."""


@dataclass(frozen=True)
class Source:
    doi: str
    formula: str
    page: str
    normalization: str
    assumptions: str


@dataclass(frozen=True)
class Limits:
    max_derivative: int = 12
    max_operations: int = 20000
    max_basis: int = 24
    max_unknowns: int = 16
    timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        import math

        for value in (self.max_derivative, self.max_operations, self.max_basis, self.max_unknowns):
            if type(value) is not int or value < 0:
                raise SEMError("structural limits must be nonnegative integers")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds < 0:
            raise SEMError("timeout must be finite and nonnegative")

    def check_order(self, order: int) -> None:
        if type(order) is not int or order < 0:
            raise SEMError("derivative order must be a nonnegative integer")
        if order > self.max_derivative:
            raise LimitError(f"derivative order {order} exceeds {self.max_derivative}")

    def check_expression(self, expression: sp.Basic) -> None:
        if sp.count_ops(expression) > self.max_operations:
            raise LimitError(f"expression exceeds {self.max_operations} operations")


@dataclass(frozen=True)
class EquationSpec:
    expression: sp.Expr
    independent: tuple[sp.Symbol, ...]
    dependent: AppliedUndef
    parameters: tuple[sp.Symbol, ...] = ()
    assumptions: Conditions = ()
    constraints: Conditions = ()
    source: Source | None = None
    kind: Literal["ode", "pde"] = "ode"

    def __post_init__(self) -> None:
        expression = sp.sympify(self.expression)
        if isinstance(expression, sp.Equality):
            expression = expression.lhs - expression.rhs
        if not isinstance(expression, sp.Expr) or expression.has(sp.Float):
            raise SEMError("equation must be an exact SymPy expression")
        arity = {"ode": 1, "pde": 2}.get(self.kind)
        if (arity != len(self.independent) or len(set(self.independent)) != arity
                or any(not isinstance(symbol, sp.Symbol) for symbol in self.independent)
                or not isinstance(self.dependent, AppliedUndef)
                or self.dependent.args != self.independent):
            raise SEMError("dependent function must be applied to the declared independent variables")
        if expression.atoms(AppliedUndef) - {self.dependent}:
            raise SEMError("equation must contain a single dependent function")
        if (any(not isinstance(symbol, sp.Symbol) for symbol in self.parameters)
                or len(set(self.parameters)) != len(self.parameters)
                or set(self.parameters).intersection(self.independent)):
            raise SEMError("parameters must be distinct symbols independent of the coordinates")
        used = expression.free_symbols.union(*(condition.free_symbols for condition in
                                               (*self.assumptions, *self.constraints)))
        if undeclared := used - set(self.independent) - set(self.parameters):
            raise SEMError(f"undeclared equation parameters: {sorted(map(str, undeclared))}")
        object.__setattr__(self, "expression", expression)


@dataclass(frozen=True)
class ReductionSpec:
    kind: Literal["traveling", "complex"] = "traveling"
    k: sp.Expr = sp.S.One
    omega: sp.Expr = sp.S.Zero
    shift: sp.Expr = sp.S.Zero
    speed: sp.Expr = sp.S.Zero
    z: sp.Symbol = Z
    integrate: bool = False
    integration_constant: sp.Expr | None = None
    constraints: Conditions = ()
    original: EquationSpec | None = None


@dataclass(frozen=True)
class ReductionResult:
    equation: EquationSpec
    reduction: ReductionSpec
    coordinate: sp.Expr
    phase: sp.Expr
    imaginary: sp.Expr = sp.S.Zero
    first_integral: sp.Expr | None = None
    conditions: Conditions = ()


@dataclass(frozen=True)
class AuxiliarySpec:
    id: str
    parameters: Mapping[str, sp.Expr]
    polynomial: sp.Expr
    squared: bool
    source: Source
    availability: Availability
    w: sp.Symbol = W
    v: sp.Symbol = V
    z: sp.Symbol = Z

    @property
    def differential_law(self) -> sp.Expr:
        return (self.v**2 if self.squared else self.v) - self.polynomial

    def with_parameters(self, **parameters: sp.Expr) -> AuxiliarySpec:
        from sem_core.simplest import get_auxiliary

        return get_auxiliary(self.id, {**self.parameters, **parameters}, z=self.z)

    def validate(self):
        from sem_core.simplest import validate

        return validate(self)

    def differentiate(self, expression, order=1, **kwargs):
        from sem_core.symbolic import differentiate

        return differentiate(expression, self, order, **kwargs)

    def reduce(self, expression, **kwargs):
        from sem_core.symbolic import normal_form

        return normal_form(expression, self, **kwargs)

    def singularity_orders(self):
        from sem_core.simplest import singularity_orders

        return singularity_orders(self)

    def solution_branches(self, **kwargs):
        from sem_core.simplest import solution_branches

        return solution_branches(self, **kwargs)

    def evaluate(self, branch, grid):
        from sem_core.exact import evaluate_profile

        ansatz = AnsatzSpec(self.w, (), (), 1, "identity")
        return evaluate_profile(CandidateSolution(ansatz, self, branch=branch), grid)

    def verify_auxiliary(self, branch, **kwargs):
        from sem_core.simplest import verify_auxiliary

        return verify_auxiliary(self, branch, **kwargs)


@dataclass(frozen=True)
class AuxiliaryValidation:
    degree: int
    degenerate: bool
    repeated_roots: tuple[sp.Expr, ...]
    conditions: Conditions = ()


@dataclass(frozen=True)
class Parametrization:
    xi: sp.Symbol
    profile: sp.Expr
    rate: sp.Expr
    interval: sp.Set
    reference: sp.Expr
    shift: sp.Expr = sp.S.Zero
    coordinate: sp.Expr | None = None
    conditions: Conditions = ()
    source: Source | None = None


@dataclass(frozen=True)
class AuxiliaryBranch:
    name: str
    availability: Availability
    expression: sp.Expr | None = None
    conditions: Conditions = ()
    domain: sp.Set = sp.S.Reals
    stationary: sp.Expr | None = None
    initial: tuple[sp.Expr, sp.Expr] | None = None
    sign: int = 1
    velocity: sp.Expr | None = None
    parametrization: Parametrization | None = None
    # Internal certificate for a generalized Weierstrass or Jacobi pullback.
    elliptic: tuple[sp.Expr, ...] = ()


@dataclass(frozen=True)
class NormalForm:
    expression: sp.Expr
    numerator: sp.Expr
    denominator: sp.Expr
    conditions: Conditions = ()


@dataclass(frozen=True)
class AnsatzSpec:
    expression: sp.Expr
    coefficients: tuple[sp.Symbol, ...]
    conditions: Conditions
    order: int
    family: str
    original_basis: tuple[sp.Expr, ...] = ()
    effective_basis: tuple[sp.Expr, ...] = ()
    coefficient_map: tuple[sp.Expr, ...] = ()


@dataclass(frozen=True)
class CoefficientSystem:
    normal_form: NormalForm
    equations: tuple[sp.Expr, ...]
    unknowns: tuple[sp.Symbol, ...]
    fixed_parameters: tuple[sp.Symbol, ...]
    constraints: Conditions
    equation: EquationSpec
    auxiliary: AuxiliarySpec
    ansatz: AnsatzSpec
    reduction: ReductionSpec | None = None
    branch: AuxiliaryBranch | None = None


@dataclass(frozen=True)
class CandidateSolution:
    ansatz: AnsatzSpec
    auxiliary: AuxiliarySpec
    substitutions: Mapping[sp.Symbol, sp.Expr] = field(default_factory=dict)
    free_parameters: tuple[sp.Symbol, ...] = ()
    branch: AuxiliaryBranch | None = None
    domain: sp.Set = sp.S.Reals
    conditions: Conditions = ()
    reduction: ReductionSpec | None = None


@dataclass(frozen=True)
class VerificationResult:
    status: Status
    residual: sp.Expr | None
    conditions: Conditions = ()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class SolveResult:
    status: Literal["solved", "no_solution", "inconclusive", "timeout", "unsupported"]
    candidates: tuple[CandidateSolution, ...] = ()
    diagnostics: tuple[str, ...] = ()
    verifications: tuple[VerificationResult, ...] = ()


@dataclass(frozen=True)
class ProfileResult:
    status: Literal["evaluated", "rejected", "unsupported"]
    grid: tuple[float, ...]
    values: tuple[float, ...] = ()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class BalanceResult:
    exponent: sp.Expr
    amplitudes: tuple[sp.Expr, ...]
    leading_equation: sp.Expr
    conditions: Conditions = ()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class OrderSelection:
    order: int | None
    diagnostics: tuple[str, ...] = ()


def substitute_auxiliary(auxiliary: AuxiliarySpec, values: Mapping[sp.Symbol, sp.Expr]) -> AuxiliarySpec:
    return replace(auxiliary, polynomial=auxiliary.polynomial.subs(values, simultaneous=True),
                   parameters={key: value.subs(values, simultaneous=True)
                               for key, value in auxiliary.parameters.items()})
