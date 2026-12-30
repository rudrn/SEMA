import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace

from sema.agent.extension import discover, extend
from sema.agent.harness import investigate
from sema.agent.report_writer import record_narrative, write_narrative
from sema.agent.state import EventSink, ResearchState
from sema.agent.strategy import (
    MIN_NONCONSTANT_HYPOTHESES,
    complete_hypothesis_coverage,
    deterministic,
    evaluated_nonconstant_hypotheses,
    planned_coverage,
)
from sema.config import Limits
from sema.llm.base import ConfigurationError, Provider, ProviderError
from sema.reporting.renderer import markdown
from sema.tools.executor import BudgetExhausted, ToolExecutor

from .contracts import EXTENSIONS, ResearchRequest, RunStatus
from .process import MathExecutor


async def _heuristic_then_agent(
    tools: ToolExecutor, provider: Provider | None, total: Limits
) -> tuple[RunStatus, str]:
    """Finish and persist the base search before offering any work to the model."""
    state = tools.state
    try:
        reason = await deterministic(tools)
    except BudgetExhausted as error:
        if str(error) != "cas_time":
            raise
        reason = "cas_time"
    finally:
        tools.limits = total

    base_ids = list(state.solutions)
    stage = {
        "reason": reason,
        "cas_seconds": state.metrics["cas_seconds"],
        "tool_calls": state.tool_calls,
        "solution_ids": base_ids,
        "coverage": planned_coverage(tools, reason if reason == "cas_time" else None),
    }
    state.metrics["heuristic_stage"] = stage
    await state.event("heuristic_stage_finished", **stage)
    if (
        not tools.needs_reduction
        and "nonconstant" in tools.request.target_solution_types
    ):
        tools.operation_budget(total.tool_seconds)
        if total.tool_calls is not None and state.tool_calls >= total.tool_calls:
            raise BudgetExhausted("tool_calls")
        await discover(tools, provider)
    if reason == "cas_time":
        return "budget_exhausted", "heuristic_cas_time"
    return "completed", reason


async def conduct(
    request: ResearchRequest,
    limits: Limits,
    emit: EventSink,
    math: MathExecutor,
    provider: Provider | None,
    *,
    checkpoint: dict | None = None,
    draft_report: Callable[[RunStatus, str], Awaitable[dict]] | None = None,
) -> tuple[RunStatus, str]:
    state = ResearchState(emit)
    if checkpoint:
        state.restore(checkpoint)
    initial = limits
    if request.mode == "heuristic_then_agent" and (
        first := request.search_budget.heuristic_cas_seconds
    ):
        initial = replace(
            limits,
            cas_seconds=min(first, limits.cas_seconds)
            if limits.cas_seconds is not None
            else first,
        )
    tools = ToolExecutor(request, initial, state, math)
    if checkpoint:
        await state.event("research_resumed", source=state.resumed_from)
    outcome: tuple[RunStatus, str] | None = None
    search_finished = False
    try:
        async with asyncio.timeout(limits.run_seconds) as overall:
            if request.mode == "agent" and provider is None:
                raise ConfigurationError("agent mode requires DEEPSEEK_API_KEY")
            if state.analysis.get("status") != "analyzed":
                await tools.analyze()
            else:
                tools.prepare_plan()
            if request.mode != "agent" or provider is None:
                try:
                    if request.mode == "heuristic_then_agent":
                        outcome = await _heuristic_then_agent(tools, provider, limits)
                    else:
                        if request.mode in EXTENSIONS:
                            await extend(tools, provider)
                        reason = await deterministic(tools)
                        outcome = "completed", reason
                except BudgetExhausted as error:
                    outcome = "budget_exhausted", str(error)
                if request.adaptive_search or tools.optimized:
                    state.hypothesis_coverage = planned_coverage(
                        tools, outcome[1] if outcome[0] == "budget_exhausted" else None
                    )
                    await state.event(
                        "hypothesis_coverage", **state.hypothesis_coverage
                    )
                return outcome

            deadline = overall.when()
            if (
                request.editorial_review
                and deadline is not None
                and limits.run_seconds is not None
            ):
                deadline -= min(20, limits.run_seconds / 4)
            exhaustive = limits.agent_steps is None
            try:
                async with asyncio.timeout_at(deadline):
                    try:
                        outcome = "completed", await investigate(tools, provider)
                    except BudgetExhausted as error:
                        outcome = "budget_exhausted", str(error)
                    except ProviderError as error:
                        if not (exhaustive or request.expand_auxiliary_search):
                            raise
                        await state.event(
                            "agent_provider_unavailable", reason=str(error)
                        )
                        outcome = "completed", "agent_provider_unavailable"
                    if tools.optimized:
                        await state.event(
                            "agent_handoff",
                            reason=outcome[1],
                            pending=len(tools.pending_trials()),
                            remaining=tools.budget(),
                        )
                    await complete_hypothesis_coverage(tools)
            except (TimeoutError, BudgetExhausted) as error:
                if isinstance(error, TimeoutError):
                    state.record_interrupted_operation()
                limit = "wall_time" if isinstance(error, TimeoutError) else str(error)
                await state.event("coverage_budget_exhausted", reason=limit)
                if outcome is None or outcome[0] != "budget_exhausted":
                    outcome = "budget_exhausted", limit

            if (
                tools.optimized
                and outcome == ("budget_exhausted", "agent_steps")
                and not tools.pending_trials()
            ):
                outcome = "completed", "catalog_exhausted"
            if exhaustive and outcome[0] == "completed":
                outcome = "completed", "catalog_exhausted"
            if "nonconstant" in request.target_solution_types:
                if (
                    exhaustive
                    or request.adaptive_search
                    or request.expand_auxiliary_search
                ):
                    state.hypothesis_coverage = planned_coverage(
                        tools,
                        outcome[1]
                        if tools.pending_trials() and outcome[0] == "budget_exhausted"
                        else None,
                    )
                    if tools.needs_reduction and outcome[0] == "completed":
                        outcome = "completed", "hypothesis_coverage_limited"
                else:
                    evaluated = evaluated_nonconstant_hypotheses(tools)
                    reason = None
                    if evaluated < MIN_NONCONSTANT_HYPOTHESES:
                        reason = outcome[1]
                        if outcome[0] == "completed":
                            reason = (
                                "reduction_unavailable"
                                if tools.needs_reduction
                                else "allowed_trials_exhausted"
                            )
                            outcome = "completed", "hypothesis_coverage_limited"
                    state.hypothesis_coverage = {
                        "required": MIN_NONCONSTANT_HYPOTHESES,
                        "evaluated": evaluated,
                        "reason": reason,
                    }
                await state.event("hypothesis_coverage", **state.hypothesis_coverage)

            search_finished = True
            if not request.editorial_review:
                return outcome
            document = (
                await draft_report(*outcome)
                if draft_report is not None
                else {
                    "id": "draft",
                    "status": outcome[0],
                    "reason": outcome[1],
                    "input": request.model_dump(mode="json"),
                    "limits": asdict(limits),
                    "research": state.snapshot(),
                }
            )
            draft = await asyncio.to_thread(markdown, document)
            await write_narrative(state, limits, provider, draft)
            return outcome
    except TimeoutError:
        state.record_interrupted_operation()
        if tools.optimized and not search_finished:
            state.hypothesis_coverage = planned_coverage(tools, "wall_time")
            await state.event("hypothesis_coverage", **state.hypothesis_coverage)
        if search_finished and outcome is not None:
            await record_narrative(state, "unavailable", reason="wall_time")
            return outcome
        return "budget_exhausted", "wall_time"
    except BudgetExhausted as error:
        await state.event("research_budget_exhausted", reason=str(error))
        return "budget_exhausted", str(error)
    except (ConfigurationError, ProviderError) as error:
        return "failed", str(error)
