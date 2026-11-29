import re
from collections import Counter
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from sema.config import Limits
from sema.llm.base import Provider, ProviderError
from sema.templating import templates
from sema.tools.executor import ToolExecutor

from .context import compact
from .state import ResearchState

Paragraph = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=900)
]


class Narrative(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reduction: Paragraph
    balance: Paragraph
    method: Paragraph
    outcome: Paragraph


def reserved_tokens(limits: Limits) -> int:
    # Small explicit budgets still prioritize the research itself.
    return min(5_000, limits.tokens // 4) if limits.tokens >= 12_000 else 0


def _preview(item: dict | None, limit: int = 160) -> str | None:
    if item is None:
        return None
    text = item["text"]
    return text if len(text) <= limit else text[:limit] + "…"


def _evidence(tools: ToolExecutor, status: str, reason: str) -> dict:
    state = tools.state
    analysis = state.analysis
    hypotheses = []
    for item in state.hypotheses.values():
        result = item.get("result", {})
        hypotheses.append(
            {
                "auxiliary": item["auxiliary"],
                "family": item.get("family", "polynomial"),
                "weight": item["degree"],
                "status": item["status"],
                "ansatz": _preview(result.get("ansatz")),
                "equations": sum(
                    len(component.get("coefficient_system", []))
                    for component in result.get("components", [result])
                ),
                "verified_branches": sum(
                    candidate["status"] == "verified"
                    for candidate in item.get("candidates", [])
                ),
            }
        )
    return {
        "kind": tools.equation["kind"],
        "equation": tools.equation["expression"],
        "phase": _preview(analysis.get("phase")),
        "wave_input": (
            tools.request.equation.traveling_wave.model_dump(mode="json")
            if tools.request.equation.traveling_wave
            else None
        ),
        "wave_origin": analysis.get("phase_origin"),
        "wave_solve_for": sorted(
            {
                name
                for coefficient in analysis.get("evidence", {}).get(
                    "phase_coefficients", []
                )
                for name in coefficient["solve_for"]
            }
        ),
        "reduced_equation": _preview(analysis.get("reduced_equation"), 260),
        "analysis_status": analysis.get("status"),
        "pole_orders": analysis.get(
            "pole_orders", analysis.get("logistic_degrees", [])
        ),
        "hypothesis_count": len(hypotheses),
        "hypotheses": hypotheses[:12],
        "verified_counts": dict(
            Counter(item["type"] for item in state.solutions.values())
        ),
        "verified_profiles": [
            _preview(item["profile"]) for item in list(state.solutions.values())[:6]
        ],
        "stop": {"status": status, "reason": reason},
    }


async def record_narrative(
    state: ResearchState,
    status: str,
    *,
    reason: str | None = None,
    model: str | None = None,
    tokens: int = 0,
    narrative: Narrative | None = None,
) -> None:
    state.report_narrative = {
        "status": status,
        "reason": reason,
        "model": model,
        "tokens": tokens,
        "sections": narrative.model_dump() if narrative else {},
    }
    await state.event(
        "report_narrative", status=status, reason=reason, model=model, tokens=tokens
    )


async def write_narrative(
    tools: ToolExecutor, provider: Provider, status: str, reason: str
) -> None:
    state = tools.state
    prompt = templates.get_template("agent/report_writer.md.j2").render()
    evidence = _evidence(tools, status, reason)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": compact(evidence)},
    ]
    remaining = tools.limits.tokens - state.tokens
    # Preview lists are supplementary to the counts and exact data in the final report.
    if remaining - len(compact(messages).encode()) < 700:
        evidence["verified_profiles"] = []
        evidence["hypotheses"] = evidence["hypotheses"][:4]
        messages[1]["content"] = compact(evidence)
    output_limit = min(700, remaining - len(compact(messages).encode()))
    if output_limit < 220:
        await record_narrative(state, "skipped", reason="tokens")
        return

    try:
        response = await provider.chat(messages, [], max_tokens=output_limit)
    except ProviderError:
        await record_narrative(state, "unavailable", reason="provider_error")
        return
    state.tokens += response.tokens
    info = {"model": response.model or state.model, "tokens": response.tokens}
    content = response.content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
    try:
        if (
            response.tool_calls
            or response.finish_reason == "length"
            or len(content) > 8_000
        ):
            raise ValueError("invalid report narrative response")
        narrative = Narrative.model_validate_json(fenced[1] if fenced else content)
    except ValueError:
        await record_narrative(state, "unavailable", reason="invalid_response", **info)
        return
    await record_narrative(state, "written", narrative=narrative, **info)
