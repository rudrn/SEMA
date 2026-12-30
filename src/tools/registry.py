from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from sema.application.contracts import DTO, AnsatzFamily, AuxiliaryId, Name, Scalar
from sema.application.trial import SolveArgs


class Empty(DTO):
    pass


class BalanceArgs(DTO):
    offset: int = Field(default=0, ge=0)


CandidateID = Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")]


class CandidateReference(DTO):
    kind: Literal["candidate"]
    id: CandidateID


class VerifyArgs(DTO):
    candidate_id: CandidateID | None = Field(
        default=None,
        description="A candidate ID returned in candidates by solve_with_ansatz. Hypothesis IDs address trials.",
    )
    reference: CandidateReference | None = None

    @model_validator(mode="after")
    def one_candidate(self) -> Self:
        if (self.candidate_id is None) == (self.reference is None):
            raise ValueError(
                "provide either a candidate reference or a legacy candidate_id"
            )
        return self

    @property
    def resolved_id(self) -> str:
        if self.reference is not None:
            return self.reference.id
        assert self.candidate_id is not None
        return self.candidate_id


class ProposeArgs(DTO):
    transformation: Literal["power_substitution", "first_integral"]
    reason: str = Field(min_length=1, max_length=240)


class BatchArgs(DTO):
    count: int = Field(ge=1, le=16, strict=True)
    auxiliaries: list[AuxiliaryId] = Field(default_factory=list, max_length=6)
    families: list[AnsatzFamily] = Field(default_factory=list, max_length=5)
    degree: int | None = Field(default=None, ge=1, le=8, strict=True)
    parametric: bool | None = None
    cas_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    stop_on: Literal["new_profile", "unresolved", "count"] = "new_profile"


class HypothesesArgs(DTO):
    id: CandidateID | None = None
    offset: int = Field(default=0, ge=0)
    prioritize: CandidateID | None = None
    priority: int = Field(default=1, ge=-3, le=3)
    retry: bool = False


class EquivalenceArgs(DTO):
    left: CandidateReference
    right: CandidateReference
    specialize: dict[Name, Scalar] = Field(default_factory=dict, max_length=3)
    limit: bool = False


TOOLS = {
    "select_traveling_wave": (
        Empty,
        "Choose an affine traveling-wave reduction for a PDE with unspecified phase. "
        "The two phase coefficients become symbolic unknowns solved together with the ansatz.",
    ),
    "analyze_equation": (
        Empty,
        "Inspect the original equation, phase and reduced ODE.",
    ),
    "find_dominant_balance": (
        BalanceArgs,
        "Get possible balances and roots. Pass next_offset to inspect further results.",
    ),
    "list_simplest_equations": (
        Empty,
        "List enabled simplest equations, parameters, and supported ansatz weights.",
    ),
    "search_batch": (
        BatchArgs,
        "Delegate up to count pending trials to the adaptive planner and return evidence. "
        "Filters intersect. Empty lists allow all. parametric selects configured coefficient trials. "
        "Optional cas_seconds bounds this batch only. Stops on timeout or unsupported trial.",
    ),
    "solve_with_ansatz": (
        SolveArgs,
        "Inspect a proposed law and basis, construct its coefficient equations, or solve and verify. "
        "For custom basis terms supply exponent triples q, velocity, log_derivative. "
        "Alternatively use expression for a nested rational profile in Q, derivatives and a0..a7,b0..b7. "
        "Only use coefficients for configurable_coefficients of the chosen auxiliary law. "
        "Omit ansatz and phase parameters. Modes are fixed (exact value), free, or solve. "
        "Set exact_weight=false to include lower weights. Use elimination=reverse to retry with another variable order.",
    ),
    "verify_solution": (
        VerifyArgs,
        "Read the symbolic verification already performed on the "
        "original equation for a candidate in this run.",
    ),
    "propose_transformation": (
        ProposeArgs,
        "Record a mathematical proposal in the technical run. Proposals do not alter the equation.",
    ),
    "list_hypotheses": (
        HypothesesArgs,
        "List queue, budgets and profiling; use id to inspect unresolved systems, or prioritize with a trial_key. Set retry with id or prioritize to revisit an unresolved trial.",
    ),
    "compare_solutions": (
        EquivalenceArgs,
        "Compare verified families with their real domains. An exact specialize map restricts the left family. Set limit only for a continuous limit along these parameter values.",
    ),
    "finish_research": (
        Empty,
        "Finish the research and produce a report from verified evidence.",
    ),
}


def schemas(
    *, include_wave_selection: bool = True, include_batch: bool = False
) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": args.model_json_schema(),
            },
        }
        for name, (args, description) in TOOLS.items()
        if (name != "select_traveling_wave" or include_wave_selection)
        and (name != "search_batch" or include_batch)
    ]
