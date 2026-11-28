import asyncio

from sema.agent.harness import investigate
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
    try:
        async with asyncio.timeout(limits.run_seconds):
            if request.mode == "agent" and provider is None:
                raise ConfigurationError("agent mode requires DEEPSEEK_API_KEY")
            await tools.analyze()
            if request.mode == "agent" and provider is not None:
                return "completed", await investigate(tools, provider)
            return "completed", await deterministic(tools)
    except TimeoutError:
        return "budget_exhausted", "wall_time"
    except BudgetExhausted as error:
        return "budget_exhausted", str(error)
    except (ConfigurationError, ProviderError) as error:
        return "failed", str(error)
