import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict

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

from .contracts import ResearchRequest, RunStatus
from .process import MathExecutor

EXPANDED_AGENT_TIME_SHARE = 0.4


async def conduct(
    request: ResearchRequest,
    limits: Limits,
    emit: EventSink,
    math: MathExecutor,
    provider: Provider | None,
    *,
    draft_report: Callable[[RunStatus, str], Awaitable[dict]] | None = None,
) -> tuple[RunStatus, str]:
    state = ResearchState(emit)
    tools = ToolExecutor(request, limits, state, math)
    outcome: tuple[RunStatus, str] | None = None
    try:
        async with asyncio.timeout(limits.run_seconds) as overall:
            if request.mode == "agent" and provider is None:
                raise ConfigurationError("agent mode requires DEEPSEEK_API_KEY")
            await tools.analyze()
            if request.mode == "deterministic" or provider is None:
                try:
                    reason = await deterministic(tools)
                    outcome = "completed", reason
                except BudgetExhausted as error:
                    outcome = "budget_exhausted", str(error)
                if request.adaptive_search or request.expand_auxiliary_search:
                    state.hypothesis_coverage = planned_coverage(
                        tools, outcome[1] if outcome[0] == "budget_exhausted" else None
                    )
                    await state.event(
                        "hypothesis_coverage", **state.hypothesis_coverage
                    )
                return outcome

            deadline = overall.when()
            if deadline is not None and limits.run_seconds is not None:
                deadline -= min(20, limits.run_seconds / 4)
            exhaustive = limits.agent_steps is None
            try:
                async with asyncio.timeout_at(deadline):
                    agent_deadline = deadline
                    if request.expand_auxiliary_search and deadline is not None:
                        now = asyncio.get_running_loop().time()
                        agent_deadline = (
                            now + max(0, deadline - now) * EXPANDED_AGENT_TIME_SHARE
                        )
                    try:
                        async with asyncio.timeout_at(agent_deadline):
                            outcome = "completed", await investigate(tools, provider)
                    except TimeoutError:
                        await state.event(
                            "agent_search_limit", reason="coverage_time_reserved"
                        )
                        outcome = "completed", "coverage_time_reserved"
                    except BudgetExhausted as error:
                        outcome = "budget_exhausted", str(error)
                    except ProviderError as error:
                        if not (exhaustive or request.expand_auxiliary_search):
                            raise
                        await state.event(
                            "agent_provider_unavailable", reason=str(error)
                        )
                        outcome = "completed", "agent_provider_unavailable"
                    await complete_hypothesis_coverage(tools)
            except (TimeoutError, BudgetExhausted) as error:
                limit = "wall_time" if isinstance(error, TimeoutError) else str(error)
                await state.event("coverage_budget_exhausted", reason=limit)
                if outcome is None or outcome[0] != "budget_exhausted":
                    outcome = "budget_exhausted", limit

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
        if outcome is not None:
            await record_narrative(state, "unavailable", reason="wall_time")
            return outcome
        return "budget_exhausted", "wall_time"
    except BudgetExhausted as error:
        return "budget_exhausted", str(error)
    except (ConfigurationError, ProviderError) as error:
        return "failed", str(error)
