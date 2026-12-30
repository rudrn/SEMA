import keyword
from typing import Annotated, Any, Literal, Self

import sympy as sp
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from sema.mathematics.equation import InvalidEquation
from sema.mathematics.parser import MAX_TEXT, parse_equation, parse_scalars

MAX_REQUEST_BYTES = 64 * 1024

Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,23}$")]
Formula = Annotated[str, Field(min_length=1, max_length=MAX_TEXT)]
Scalar = Annotated[int, Field(strict=True, ge=-(10**18), le=10**18)] | Formula
RunStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
    "budget_exhausted",
    "interrupted",
]
ACTIVE = ("pending", "running")
AuxiliaryId = Literal[
    "logistic", "riccati", "jacobi", "weierstrass", "cubic", "quartic"
]
AnsatzFamily = Literal[
    "polynomial", "log_derivative", "laurent", "mixed", "elliptic_derivative"
]


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TravelingWave(DTO):
    k: Scalar = 1
    omega: Scalar = 0


class EquationSpec(DTO):
    kind: Literal["ode", "pde"]
    name: str | None = Field(default=None, min_length=1, max_length=80)
    expression: Formula
    dependent: Name
    independent: list[Name] = Field(min_length=1, max_length=2)
    parameters: list[Name] = Field(default_factory=list, max_length=8)
    assumptions: list[Formula] = Field(default_factory=list, max_length=8)
    solve_for: list[Name] = Field(default_factory=list, max_length=4)
    traveling_wave: TravelingWave | None = None
    first_integral: bool = False

    @model_validator(mode="after")
    def validate_equation(self) -> Self:
        names = [self.dependent, *self.independent, *self.parameters]
        if len(set(names)) != len(names) or any(
            keyword.iskeyword(name) for name in names
        ):
            raise ValueError(
                "dependent, independent and parameter names must be distinct identifiers"
            )
        if len(set(self.solve_for)) != len(self.solve_for) or not set(
            self.solve_for
        ) <= set(self.parameters):
            raise ValueError("solve_for must list distinct declared parameters")
        if self.kind == "ode" and (len(self.independent) != 1 or self.traveling_wave):
            raise ValueError("ODE requires one coordinate and no traveling_wave")
        if self.kind == "pde" and len(self.independent) != 2:
            raise ValueError("PDE requires spatial and temporal coordinates")
        wave = self.traveling_wave
        try:
            parse_equation(
                self.expression,
                self.dependent,
                self.independent,
                self.parameters,
                self.assumptions,
                (str(wave.k), str(wave.omega)) if wave else None,
            )
        except InvalidEquation as error:
            raise ValueError(str(error)) from error
        return self


class SearchBudget(DTO):
    run_seconds: float | None = Field(default=None, gt=0)
    tool_seconds: float | None = Field(default=None, gt=0)
    cas_seconds: float | None = Field(default=None, gt=0)
    heuristic_cas_seconds: float | None = Field(default=None, gt=0)
    agent_steps: int | None = Field(default=None, ge=1)
    tool_calls: int | None = Field(default=None, ge=1)
    tokens: int | None = Field(default=None, ge=1)
    max_degree: int | None = Field(default=None, ge=1)


class RiccatiParameters(DTO):
    a: Scalar = Field(-1, validation_alias=AliasChoices("a", "r2"))
    b: Scalar = Field(0, validation_alias=AliasChoices("b", "r1"))
    c: Scalar = Field(1, validation_alias=AliasChoices("c", "r0"))


class JacobiParameters(DTO):
    m: Scalar | None = None
    quartic: list[Scalar] | None = Field(default=None, min_length=5, max_length=5)
    form: Literal["sn", "cn", "dn"] = "sn"

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        if self.quartic is not None and (self.m is not None or self.form != "sn"):
            raise ValueError("provide either m or quartic")
        return self


class WeierstrassParameters(DTO):
    g2: Scalar = 4
    g3: Scalar = 0


class CubicParameters(DTO):
    c0: Scalar = 0
    c1: Scalar = -4
    c2: Scalar = 0
    c3: Scalar = 4


class QuarticParameters(DTO):
    c0: Scalar = 1
    c1: Scalar = 0
    c2: Scalar = "-3/2"
    c3: Scalar = 0
    c4: Scalar = "1/2"


class AuxiliaryParameters(DTO):
    riccati: RiccatiParameters | None = None
    jacobi: JacobiParameters | None = None
    weierstrass: WeierstrassParameters | None = None
    cubic: CubicParameters | None = None
    quartic: QuarticParameters | None = None

    def scalars(self, *, explicit_only: bool = False) -> dict[str, dict[str, str]]:
        config = self.model_dump(exclude_none=True, exclude_unset=explicit_only)
        jacobi = config.get("jacobi", {})
        form = jacobi.pop("form", "sn")
        if "quartic" in jacobi:
            config["jacobi"] = {
                f"p{i}": value for i, value in enumerate(jacobi["quartic"])
            }
        elif form != "sn" and not explicit_only:
            config["jacobi"] = {f"{form}_modulus": jacobi.get("m", "1/2")}
        return {
            name: {key: str(value) for key, value in parameters.items()}
            for name, parameters in config.items()
        }


class EquationSource(DTO):
    document: str = Field(min_length=1, max_length=240)
    equation_number: int = Field(ge=1)
    page: int = Field(ge=1)
    specialization: str | None = Field(default=None, max_length=500)


SearchMode = Literal[
    "deterministic",
    "baseline",
    "heuristic",
    "heuristic_then_agent",
    "agent",
    "random_extension",
    "llm_extension",
    "discovery",
    "extended_heuristic",
]
EXTENSIONS = {"extended_heuristic", "random_extension", "llm_extension", "discovery"}


class ResearchRequest(DTO):
    source: EquationSource | None = None
    schema_version: Literal[1] = 1
    equation: EquationSpec
    mode: SearchMode = "deterministic"
    open_extension: bool = False
    extension_seed: int = Field(default=0, ge=0, le=2**63 - 1)
    report_verbosity: Literal["summary", "standard", "detailed"] = "standard"
    editorial_review: bool = False
    adaptive_search: bool = False
    expand_auxiliary_search: bool = False
    search_budget: SearchBudget = Field(default_factory=SearchBudget)
    target_solution_types: list[Literal["nonconstant", "constant"]] = Field(
        default_factory=lambda: ["nonconstant", "constant"], min_length=1, max_length=2
    )

    auxiliary_equations: list[AuxiliaryId] = Field(
        default_factory=lambda data: (
            ["logistic", "jacobi"] if data["mode"] != "deterministic" else ["logistic"]
        ),
        min_length=1,
        max_length=6,
    )
    ansatz_families: list[AnsatzFamily] = Field(
        default_factory=lambda data: (
            ["polynomial", "log_derivative"]
            if data["mode"] != "deterministic"
            else ["polynomial"]
        ),
        min_length=1,
        max_length=5,
    )
    auxiliary_parameters: AuxiliaryParameters = Field(
        default_factory=AuxiliaryParameters
    )

    @model_validator(mode="before")
    @classmethod
    def default_agent_expansion(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("mode")
            in {"baseline", "heuristic", "heuristic_then_agent", "agent", *EXTENSIONS}
            and "auxiliary_equations" not in data
        ):
            return {"expand_auxiliary_search": True, **data}
        return data

    @model_validator(mode="after")
    def validate_catalog(self) -> Self:
        first = self.search_budget.heuristic_cas_seconds
        total = self.search_budget.cas_seconds
        if first is not None and (
            self.mode != "heuristic_then_agent"
            or (total is not None and first >= total)
        ):
            raise ValueError(
                "heuristic_cas_seconds requires heuristic_then_agent and must be below the total CAS budget"
            )
        if len(set(self.auxiliary_equations)) != len(self.auxiliary_equations):
            raise ValueError("auxiliary_equations must be distinct")
        if len(set(self.ansatz_families)) != len(self.ansatz_families):
            raise ValueError("ansatz_families must be distinct")
        symbols = {
            name: sp.Symbol(name, real=True) for name in self.equation.parameters
        }
        for name, scalars in self.auxiliary_parameters.scalars().items():
            if (
                name not in self.auxiliary_equations
                and not self.expand_auxiliary_search
            ):
                raise ValueError(
                    "auxiliary parameters require an enabled simplest equation"
                )
            parse_scalars(scalars, symbols)
        return self
