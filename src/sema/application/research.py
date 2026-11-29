import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict

from sema.agent.harness import investigate
from sema.agent.report_writer import record_narrative, write_narrative
from sema.agent.state import EventSink, ResearchState
from sema.agent.strategy import (
    MIN_NONCONSTANT_HYPOTHESES,
    attempted_nonconstant_hypotheses,
    complete_hypothesis_coverage,
    deterministic,
    evaluated_nonconstant_hypotheses,
    nonconstant_trials,
)
from sema.config import Limits
from sema.llm.base import ConfigurationError, Provider, ProviderError
from sema.reporting.renderer import markdown
from sema.tools.executor import BudgetExhausted, ToolExecutor

from .contracts import ResearchRequest, RunStatus
from .process import MathExecutor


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
                return "completed", await deterministic(tools)

            deadline = overall.when()
            if deadline is not None and limits.run_seconds is not None:
                deadline -= min(20, limits.run_seconds / 4)
            exhaustive = limits.agent_steps is None
            try:
                async with asyncio.timeout_at(deadline):
                    try:
                        outcome = "completed", await investigate(tools, provider)
                    except BudgetExhausted as error:
                        outcome = "budget_exhausted", str(error)
                    except ProviderError as error:
                        if not exhaustive:
                            raise
                        await state.event(
                            "agent_provider_unavailable", reason=str(error)
                        )
                        outcome = "completed", "agent_provider_unavailable"
                    await complete_hypothesis_coverage(tools)
            except TimeoutError:
                outcome = "budget_exhausted", "wall_time"
            except BudgetExhausted as error:
                outcome = "budget_exhausted", str(error)

            if exhaustive and outcome[0] == "completed":
                outcome = "completed", "catalog_exhausted"
            if "nonconstant" in request.target_solution_types:
                if exhaustive:
                    state.hypothesis_coverage = {
                        "planned": len(nonconstant_trials(tools)),
                        "attempted": attempted_nonconstant_hypotheses(tools),
                        "evaluated": evaluated_nonconstant_hypotheses(tools),
                        "reason": "reduction_unavailable"
                        if tools.needs_reduction
                        else None,
                    }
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
