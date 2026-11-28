import asyncio

from sema.agent.harness import investigate
from sema.agent.report_writer import record_narrative, write_narrative
from sema.agent.state import EventSink, ResearchState
from sema.agent.strategy import deterministic
from sema.config import Limits
from sema.llm.base import ConfigurationError, Provider, ProviderError
from sema.tools.executor import BudgetExhausted, ToolExecutor

from .contracts import ResearchRequest, RunStatus
from .process import MathExecutor


async def conduct(
    request: ResearchRequest,
    limits: Limits,
    emit: EventSink,
    math: MathExecutor,
    provider: Provider | None,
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
            assert deadline is not None
            reserve = min(20, limits.run_seconds / 4)
            try:
                async with asyncio.timeout_at(deadline - reserve):
                    outcome = "completed", await investigate(tools, provider)
            except TimeoutError:
                outcome = "budget_exhausted", "wall_time"
            except BudgetExhausted as error:
                outcome = "budget_exhausted", str(error)

            await write_narrative(tools, provider, *outcome)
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
