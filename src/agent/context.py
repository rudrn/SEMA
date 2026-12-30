import json
from collections import Counter

from sema.templating import templates
from sema.tools.executor import ToolExecutor

from .strategy import (
    evaluated_nonconstant_hypotheses,
    nonconstant_trials,
    planned_coverage,
)

MAX_CONTEXT_BYTES = 64_000


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt(
    tools: ToolExecutor,
    template: str = "agent/researcher.md.j2",
    *,
    open_search: bool = False,
) -> str:
    catalog = tools.catalog()
    return templates.get_template(template).render(
        open_search=open_search,
        optimized=tools.optimized,
        auxiliaries=[item["id"] for item in catalog],
        families={family for item in catalog for family in item["weights"]},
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
    if tools.optimized:
        hypotheses = list(state.hypotheses.values())
        summary.update(
            reduced_equation=analysis.get("reduced_equation", {}).get("text", "")[:800],
            recent_outcomes=[tools.observation(h) for h in hypotheses[-6:]],
            unresolved_ids=[
                h["id"]
                for h in hypotheses
                if h.get("branch_status") in {"unresolved", "timeout", "interrupted"}
                or h.get("result", {}).get("unresolved_branches")
            ][-12:],
            pending_by_law=dict(
                Counter(t["auxiliary"] for t in tools.pending_trials())
            ),
            recent_profiles=[
                {"id": s["id"], "profile_preview": s["profile"]["text"][:180]}
                for s in list(state.solutions.values())[-4:]
            ],
            remaining_tokens=tools.limits.tokens - state.tokens
            if tools.limits.tokens
            else None,
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": compact(summary)},
    ]
    if len(compact(messages).encode()) > MAX_CONTEXT_BYTES:
        equation["assumptions"] = [item[:384] for item in equation["assumptions"]]
        summary["assumption_previews"] = True
        messages[-1]["content"] = compact(summary)
    if history and len(compact(messages + history).encode()) > MAX_CONTEXT_BYTES:
        # Preserve the assistant/tool pairing even for large coefficient systems.
        # Mark previews explicitly so the model cannot treat them as full evidence.
        available = MAX_CONTEXT_BYTES - len(compact(messages + history[:1]).encode())
        preview_chars = max(0, available // (6 * max(1, len(history) - 1)) - 128)
        history = [
            history[0],
            *(
                {
                    **item,
                    "content": compact(
                        {
                            "truncated": True,
                            "preview": item["content"][:preview_chars],
                        }
                    ),
                }
                for item in history[1:]
            ),
        ]
    if len(compact(messages + history).encode()) <= MAX_CONTEXT_BYTES:
        messages.extend(history)
    elif history:
        summary["previous_tool_results_omitted"] = True
        messages[-1]["content"] = compact(summary)
    return messages
