import json
from time import monotonic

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
    previous_idle = None
    search_token_limit = (
        None if limits.tokens is None else limits.tokens - reserved_tokens(limits)
    )
    while limits.agent_steps is None or state.agent_steps < limits.agent_steps:
        if tools.optimized:
            tools.operation_budget(limits.tool_seconds)
            if limits.tool_calls is not None and state.tool_calls >= limits.tool_calls:
                raise BudgetExhausted("tool_calls")
        progress = (
            len(state.hypotheses),
            tuple((name, result.get("offset")) for name, result in inspections.items()),
            tools.needs_reduction,
            len(tools.inspected_trials),
        )
        definitions = [
            schema
            for schema in schemas(
                include_wave_selection=tools.needs_reduction,
                include_batch=tools.optimized,
            )
            if (schema["function"]["name"] == "list_hypotheses" and tools.optimized)
            or schema["function"]["name"] not in inspections
            or inspections[schema["function"]["name"]].get("next_offset") is not None
        ]
        messages = context(tools, history, system_prompt, inspections)
        # Use input UTF-8 size as a conservative preflight and provider usage for accounting.
        remaining = (
            4096
            if search_token_limit is None
            else (
                search_token_limit
                - state.tokens
                - len(compact([messages, definitions]).encode())
            )
        )
        if remaining < 1:
            raise BudgetExhausted("tokens")
        started = monotonic()
        try:
            response = await provider.chat(
                messages,
                definitions,
                max_tokens=min(remaining, 4096),
            )
        finally:
            state.metrics["llm_seconds"] += monotonic() - started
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
        if search_token_limit is not None and (
            state.tokens >= search_token_limit or response.finish_reason == "length"
        ):
            raise BudgetExhausted("tokens")
        if response.finish_reason == "length" and not response.tool_calls:
            return "agent_response_incomplete"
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
            if tools.optimized and result.get("id") in state.hypotheses:
                result["observation"] = tools.observation(
                    state.hypotheses[result["id"]]
                )
            if result["status"] != "error":
                if call.name in ("analyze_equation", "find_dominant_balance"):
                    inspections[call.name] = result
                elif call.name == "list_simplest_equations":
                    inspections[call.name] = {"status": "see current summary"}
                elif call.name == "list_hypotheses":
                    query = json.loads(call.arguments)
                    if not query.get("id"):
                        inspections[call.name] = {
                            "status": "see current summary",
                            "offset": query.get("offset", 0),
                            "next_offset": result.get("next_offset"),
                        }
                elif call.name == "select_traveling_wave":
                    inspections.clear()
            if result["status"] == "finished":
                return "finish_research"
            history.append(
                {"role": "tool", "tool_call_id": call.id, "content": compact(result)}
            )
        idle = progress == (
            len(state.hypotheses),
            tuple((name, result.get("offset")) for name, result in inspections.items()),
            tools.needs_reduction,
            len(tools.inspected_trials),
        )
        signature = tuple((call.name, call.arguments) for call in response.tool_calls)
        if idle and (
            limits.agent_steps is None
            or (tools.optimized and signature == previous_idle)
        ):
            return "agent_stalled"
        previous_idle = signature if idle else None
    raise BudgetExhausted("agent_steps")
