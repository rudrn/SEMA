import json
from collections import Counter

from sema.templating import templates
from sema.tools.executor import ToolExecutor

from .strategy import evaluated_nonconstant_hypotheses, nonconstant_trials

MAX_CONTEXT_BYTES = 12_000


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt(tools: ToolExecutor) -> str:
    return templates.get_template("agent/researcher.md.j2").render(
        auxiliaries=tools.request.auxiliary_equations,
        families=tools.request.ansatz_families,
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
        "max_degree": tools.limits.max_degree,
        "pole_orders": analysis.get(
            "pole_orders", analysis.get("logistic_degrees", [])
        ),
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
            for item in state.hypotheses.values()
        ],
        "verified": list(state.solutions)[:24],
        "verified_counts": dict(
            Counter(item["type"] for item in state.solutions.values())
        ),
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
