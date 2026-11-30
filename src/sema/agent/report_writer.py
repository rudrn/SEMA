import re
from time import monotonic
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from sema.config import Limits
from sema.llm.base import Provider, ProviderError
from sema.templating import templates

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
    return (
        min(5_000, limits.tokens // 4)
        if limits.tokens is not None and limits.tokens >= 12_000
        else 0
    )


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
    state: ResearchState, limits: Limits, provider: Provider, draft: str
) -> None:
    prompt = templates.get_template("agent/report_writer.md.j2").render()
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": draft},
    ]
    # Estimate input tokens for English prose and LaTeX. Accounting uses provider usage.
    input_bytes = sum(len(message["content"].encode()) for message in messages)
    estimated_input = (input_bytes + 2) // 3
    output_limit = (
        1800
        if limits.tokens is None
        else min(1800, limits.tokens - state.tokens - estimated_input)
    )
    if output_limit < 320:
        await record_narrative(state, "skipped", reason="full_report_token_budget")
        return

    started = monotonic()
    try:
        try:
            response = await provider.chat(messages, [], max_tokens=output_limit)
        finally:
            state.metrics["llm_seconds"] += monotonic() - started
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
