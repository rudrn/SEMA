from typing import Annotated, Literal

from pydantic import Field

from sema.application.contracts import DTO


class Empty(DTO):
    pass


class SolveArgs(DTO):
    auxiliary: Literal["logistic"] = "logistic"
    degree: Annotated[int, Field(strict=True, ge=0, le=8)]


class VerifyArgs(DTO):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{24}$")


TOOLS = {
    "analyze_equation": (
        Empty,
        "Inspect the original equation, phase and reduced ODE.",
    ),
    "find_dominant_balance": (
        Empty,
        "Get possible pole balances and compatible logistic degrees.",
    ),
    "list_simplest_equations": (
        Empty,
        "List available simplest equations and their pole orders.",
    ),
    "solve_with_ansatz": (
        SolveArgs,
        "Solve and verify a logistic polynomial of exact degree N. "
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


def schemas() -> list[dict]:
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
    ]
