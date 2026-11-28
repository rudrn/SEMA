import keyword
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sema.mathematics.equation import InvalidEquation
from sema.mathematics.parser import MAX_TEXT, parse_equation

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


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TravelingWave(DTO):
    k: Scalar = 1
    omega: Scalar = 0


class EquationSpec(DTO):
    kind: Literal["ode", "pde"]
    expression: Formula
    dependent: Name
    independent: list[Name] = Field(min_length=1, max_length=2)
    parameters: list[Name] = Field(default_factory=list, max_length=8)
    assumptions: list[Formula] = Field(default_factory=list, max_length=8)
    solve_for: list[Name] = Field(default_factory=list, max_length=4)
    traveling_wave: TravelingWave | None = None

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
        if self.kind == "pde" and (
            len(self.independent) != 2 or self.traveling_wave is None
        ):
            raise ValueError(
                "PDE requires spatial and temporal coordinates and traveling_wave"
            )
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
    agent_steps: int | None = Field(default=None, ge=1)
    tool_calls: int | None = Field(default=None, ge=1)
    tokens: int | None = Field(default=None, ge=1)
    max_degree: int | None = Field(default=None, ge=1)


class ResearchRequest(DTO):
    schema_version: Literal[1] = 1
    equation: EquationSpec
    mode: Literal["deterministic", "agent"] = "deterministic"
    search_budget: SearchBudget = Field(default_factory=SearchBudget)
    target_solution_types: list[Literal["nonconstant", "constant"]] = Field(
        default_factory=lambda: ["nonconstant", "constant"], min_length=1, max_length=2
    )
