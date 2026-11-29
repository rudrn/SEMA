from sema.llm.base import Provider
from sema.tools.executor import BudgetExhausted, ToolExecutor
from sema.tools.registry import schemas

from .context import compact, context, prompt
from .report_writer import reserved_tokens


async def investigate(tools: ToolExecutor, provider: Provider) -> str:
    state, limits = tools.state, tools.limits
    inspections = {}
    system_prompt = prompt(tools)
    history = []
    search_token_limit = limits.tokens - reserved_tokens(limits)
    for _ in range(limits.agent_steps):
        definitions = [
            schema
            for schema in schemas(include_wave_selection=tools.needs_reduction)
            if schema["function"]["name"] not in inspections
        ]
        messages = context(tools, history, system_prompt, inspections)
        # Use input UTF-8 size as a conservative preflight and provider usage for accounting.
        remaining = (
            search_token_limit
            - state.tokens
            - len(compact([messages, definitions]).encode())
        )
        if remaining < 1:
            raise BudgetExhausted("tokens")
        response = await provider.chat(
            messages, definitions, max_tokens=min(remaining, 800)
        )
        state.agent_steps += 1
        state.tokens += response.tokens
        state.model = response.model or state.model
        await state.event(
            "agent_turn",
            tool_count=len(response.tool_calls),
            tokens=response.tokens,
            model=state.model,
            finish_reason=response.finish_reason,
        )
        if state.tokens >= search_token_limit or response.finish_reason == "length":
            raise BudgetExhausted("tokens")
        if not response.tool_calls:
            return "agent_finished"
        history = [
            {
                "role": "assistant",
                "content": response.content[:500] or None,
                "tool_calls": [call.message() for call in response.tool_calls],
            }
        ]
        for call in response.tool_calls:
            result = await tools.dispatch(call.name, call.arguments)
            if result["status"] != "error":
                if call.name in ("analyze_equation", "find_dominant_balance"):
                    inspections[call.name] = result
                elif call.name in ("list_simplest_equations", "list_hypotheses"):
                    # The current catalog and hypothesis list are always in the summary.
                    inspections[call.name] = {"status": "see current summary"}
                elif call.name == "select_traveling_wave":
                    inspections.clear()
            if result["status"] == "finished":
                return "finish_research"
            history.append(
                {"role": "tool", "tool_call_id": call.id, "content": compact(result)}
            )
    raise BudgetExhausted("agent_steps")
