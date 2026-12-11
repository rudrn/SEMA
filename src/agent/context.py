import json
from collections import Counter

from sema.templating import templates
from sema.tools.executor import ToolExecutor

from .strategy import (
    evaluated_nonconstant_hypotheses,
    nonconstant_trials,
    planned_coverage,
)

MAX_CONTEXT_BYTES = 12_000


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt(tools: ToolExecutor) -> str:
    return templates.get_template("agent/researcher.md.j2").render(
        optimized=tools.optimized,
        auxiliaries=[item["id"] for item in tools.catalog()],
        families={family for item in tools.catalog() for family in item["weights"]},
    )


def context(
    tools: ToolExecutor, history: list[dict], system_prompt: str, inspections: dict
) -> list[dict]:
    state = tools.state
    analysis = state.analysis
    equation = dict(tools.equation)
    equation["expression"] = "".join(equation["expression"].split())
    equation["assumptions"] = [
        "".join(item.split()) for item in equation["assumptions"]
    ]
    if equation["traveling_wave"]:
        equation["traveling_wave"] = {
            key: "".join(value.split()) if isinstance(value, str) else value
            for key, value in equation["traveling_wave"].items()
        }
    summary = {
        "equation": equation,
        "inspections": inspections,
        "targets": tools.request.target_solution_types,
        "planned_nonconstant_hypotheses": len(nonconstant_trials(tools))
        if "nonconstant" in tools.request.target_solution_types
        else 0,
        "evaluated_nonconstant_hypotheses": evaluated_nonconstant_hypotheses(tools),
        "pending_nonconstant_hypotheses": len(tools.pending_trials()),
        "coverage_groups": planned_coverage(tools).get("groups", {}),
        "first_integral_available": analysis.get("first_integral_available", False),
        "max_degree": tools.limits.max_degree,
        "pole_orders": analysis.get(
            "pole_orders", analysis.get("logistic_degrees", [])
        ),
        "fractional_pole_orders": [
            item["pole_order"]["text"]
            for item in analysis.get("fractional_pole_orders", [])[:8]
        ],
        "available_auxiliaries": tools.catalog(),
        "analysis_status": analysis["status"],
        "phase_origin": analysis.get("phase_origin"),
        "hypotheses": [
            [
                item["id"],
                item["auxiliary"],
                item.get("family", "polynomial"),
                item["degree"],
                item["status"],
            ]
            for item in list(state.hypotheses.values())[-24:]
        ],
        "verified": list(state.solutions)[:24],
        "verified_counts": dict(
            Counter(item["type"] for item in state.solutions.values())
        ),
        **({"budget": tools.budget()} if tools.optimized else {}),
        "remaining_steps": None
        if tools.limits.agent_steps is None
        else tools.limits.agent_steps - state.agent_steps,
        "remaining_tools": None
        if tools.limits.tool_calls is None
        else tools.limits.tool_calls - state.tool_calls,
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": compact(summary)},
    ]
    if len(compact(messages).encode()) > MAX_CONTEXT_BYTES:
        equation["assumptions"] = [item[:384] for item in equation["assumptions"]]
        summary["assumption_previews"] = True
        messages[-1]["content"] = compact(summary)
    if len(compact(messages + history).encode()) <= MAX_CONTEXT_BYTES:
        messages.extend(history)
    return messages
