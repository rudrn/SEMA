from typing import Annotated

from pydantic import Field

from sema.application.contracts import DTO, AnsatzFamily, AuxiliaryId


class Empty(DTO):
    pass


class SolveArgs(DTO):
    auxiliary: AuxiliaryId = "logistic"
    family: AnsatzFamily = "polynomial"
    degree: Annotated[int, Field(strict=True, ge=0, le=8)]


class VerifyArgs(DTO):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{24}$")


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
        Empty,
        "Get possible pole balances and compatible integer pole weights.",
    ),
    "list_simplest_equations": (
        Empty,
        "List enabled simplest equations, parameters, and supported ansatz weights.",
    ),
    "solve_with_ansatz": (
        SolveArgs,
        "Solve and verify an ansatz of exact weight N in the selected auxiliary equation and family. "
        "Use degree 0 for constants.",
    ),
    "verify_solution": (
        VerifyArgs,
        "Read the symbolic verification already performed on the "
        "original equation for a candidate in this run.",
    ),
    "list_hypotheses": (Empty, "List the hypotheses already attempted in this run."),
    "finish_research": (
        Empty,
        "Finish the research and produce a report from verified evidence.",
    ),
}


def schemas(*, include_wave_selection: bool = True) -> list[dict]:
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
        if name != "select_traveling_wave" or include_wave_selection
    ]
