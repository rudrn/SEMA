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


class SolveArgs(DTO):
    auxiliary: AuxiliaryId = "logistic"
    family: AnsatzFamily = "polynomial"
    degree: Annotated[int, Field(strict=True, ge=0, le=8)]
    coefficients: dict[Name, Coefficient] = Field(default_factory=dict, max_length=5)
    basis: list[BasisElement] = Field(default_factory=list, max_length=16)
    exact_weight: bool = True
    operation: Literal["inspect", "coefficients", "solve"] = "solve"
    elimination: Literal["default", "reverse", "groebner_first"] = "default"
    root_degree: Annotated[int, Field(strict=True, ge=2, le=4)] | None = None
    integrate: bool = False
    jacobi_form: Literal["sn", "cn", "dn"] | None = None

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
