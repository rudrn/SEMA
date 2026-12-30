from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .contracts import DTO, AnsatzFamily, AuxiliaryId, Name, Scalar


class FixedCoefficient(DTO):
    mode: Literal["fixed"]
    value: Scalar


class SymbolicCoefficient(DTO):
    mode: Literal["free", "solve"]


Coefficient = Annotated[
    FixedCoefficient | SymbolicCoefficient, Field(discriminator="mode")
]
SignedPower = Annotated[int, Field(strict=True, ge=-8, le=8)]
Power = Annotated[int, Field(strict=True, ge=0, le=8)]


class BasisElement(DTO):
    q: SignedPower = 0
    velocity: Power = 0
    log_derivative: Power = 0


class Combine(DTO):
    operation: Literal["add", "multiply"]
    arguments: list["Expression"] = Field(min_length=2, max_length=8)


class Quotient(DTO):
    operation: Literal["divide"]
    numerator: "Expression"
    denominator: "Expression"


class Derivative(DTO):
    operation: Literal["derivative"]
    argument: "Expression"


class IntegerPower(DTO):
    operation: Literal["power"]
    argument: "Expression"
    exponent: Annotated[int, Field(strict=True, ge=1, le=8)]


type Expression = (
    Annotated[str, Field(strict=True, pattern=r"^(Q|[ab][0-7])$")]
    | Annotated[int, Field(strict=True, ge=-1000, le=1000)]
    | Annotated[
        Combine | Quotient | Derivative | IntegerPower, Field(discriminator="operation")
    ]
)


def check_size(tree: Expression) -> None:
    nodes = 0

    def cost(node: Expression, depth: int) -> int:
        nonlocal nodes
        nodes += 1
        if nodes > 48 or depth > 8:
            raise ValueError("expression exceeds 48 nodes or depth 8")
        if isinstance(node, Combine):
            return sum(cost(child, depth + 1) for child in node.arguments)
        if isinstance(node, Quotient):
            return cost(node.numerator, depth + 1) + cost(node.denominator, depth + 1)
        if isinstance(node, Derivative):
            return 2 * cost(node.argument, depth + 1)
        if isinstance(node, IntegerPower):
            return node.exponent * cost(node.argument, depth + 1)
        return 1

    if cost(tree, 1) > 64:
        raise ValueError("expression expansion exceeds limit")


class SolveArgs(DTO):
    auxiliary: AuxiliaryId | Literal["energy"] = "logistic"
    family: AnsatzFamily = "polynomial"
    degree: Annotated[int, Field(strict=True, ge=0, le=8)]
    coefficients: dict[Name, Coefficient] = Field(default_factory=dict, max_length=9)
    basis: list[BasisElement] = Field(default_factory=list, max_length=16)
    expression: Expression | None = None
    exact_weight: bool = True
    operation: Literal["inspect", "coefficients", "solve"] = "solve"
    elimination: Literal["default", "reverse", "groebner_first"] = "default"
    root_degree: Annotated[int, Field(strict=True, ge=2, le=4)] | None = None
    integrate: bool = False
    jacobi_form: Literal["sn", "cn", "dn"] | None = None

    profile_power: Annotated[int, Field(strict=True, ge=-3, le=3)] = 1
    denominator_degree: Annotated[int, Field(strict=True, ge=0, le=3)] = 0

    @model_validator(mode="after")
    def check_transform(self) -> Self:
        if self.expression is not None:
            if (
                not self.degree
                or self.family != "polynomial"
                or self.basis
                or self.root_degree
                or self.profile_power != 1
                or self.denominator_degree
                or self.auxiliary == "energy"
            ):
                raise ValueError(
                    "expression replaces the basis and profile transformations"
                )
            check_size(self.expression)
        if not self.profile_power or (
            not self.degree and (self.denominator_degree or self.profile_power != 1)
        ):
            raise ValueError("use a nonzero power on a nonconstant ansatz")
        if self.profile_power < 0 and (
            self.family != "polynomial"
            or any(b.velocity or b.log_derivative for b in self.basis)
        ):
            raise ValueError("reciprocals require a basis in Q alone")
        if self.auxiliary == "energy" and (
            self.degree != 1
            or self.family != "polynomial"
            or self.root_degree
            or self.basis
            or self.integrate
            or self.jacobi_form
            or self.denominator_degree
            or self.profile_power != 1
        ):
            raise ValueError(
                "energy uses y=Q, degree=1 without additional transformations"
            )
        return self

    @model_validator(mode="after")
    def normalize_riccati_coefficients(self) -> Self:
        if self.auxiliary != "riccati":
            return self
        aliases = {"r0": "c", "r1": "b", "r2": "a"}
        normalized = {
            aliases.get(key, key): value for key, value in self.coefficients.items()
        }
        if len(normalized) != len(self.coefficients):
            raise ValueError(
                "the same Riccati coefficient was configured more than once"
            )
        self.coefficients = normalized
        return self
