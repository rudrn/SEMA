"""Advisory and exploratory interventions before ordinary coverage resumes."""

import asyncio
import json
from fractions import Fraction
from random import Random
from time import monotonic

from sema.application.trial import SolveArgs
from sema.llm.base import Provider, ProviderError, ToolCall
from sema.mathematics.simplest_equations import REGISTRY
from sema.tools.executor import ToolExecutor
from sema.tools.registry import schemas

from .context import compact, prompt
from .strategy import complete_hypothesis_coverage


def choices(tools: ToolExecutor) -> list[dict]:
    """Identical finite menu for the random and model controls."""
    state = tools.state
    orders = {Fraction(p) for p in state.analysis.get("pole_orders", [])}
    orders.update(
        Fraction(b["pole_order"]["text"])
        for b in state.analysis.get("fractional_pole_orders", [])
    )
    retried = {h.get("retry_of") for h in state.hypotheses.values()}
    retries = [
        {"retry": h["id"], "trial": h["trial"]}
        for h in state.hypotheses.values()
        if h["id"] not in retried
        and h.get("trial")
        and h["degree"]
        and not h.get("retry_of")
        and (
            h.get("branch_status") in {"timeout", "unresolved", "interrupted"}
            or h.get("result", {}).get("unresolved_branches")
        )
    ]
    pending = {t["trial_key"] for t in tools.pending_trials()}
    trials = [t for t in tools.admissible_trials() if tools.trial_key(t) in pending]
    balanced = [t for t in trials if Fraction(t.degree, t.root_degree or 1) in orders]
    return retries[-4:] + [
        {
            "trial": t.model_dump(exclude_defaults=True)
            | {"auxiliary": t.auxiliary, "family": t.family},
            "complexity": tools.complexity(t)["score"],
        }
        for t in (balanced or trials)
    ]


def evidence(tools: ToolExecutor) -> dict:
    state = tools.state
    attempts = []
    for h in list(state.hypotheses.values())[-8:]:
        result = h.get("result", {})
        systems = [
            s
            for part in result.get("components", [result])
            for s in part.get("unresolved_systems", [])
        ]
        attempts.append(
            {
                "id": h["id"],
                "trial": h.get("trial"),
                "status": h["branch_status"],
                "seconds": h.get("cas_seconds"),
                "new_profiles": h.get("new_profiles", 0),
                "unresolved": [
                    {
                        "reason": s["reason"],
                        **{
                            key: [e["text"][:150] for e in s.get(key, [])[:4]]
                            for key in ("equations", "conditions", "relations")
                        },
                    }
                    for s in systems[:2]
                ],
            }
        )
    a = state.analysis
    return {
        "equation": tools.equation,
        "ode": a.get("reduced_equation", {}).get("text"),
        "pole_orders": a.get("pole_orders"),
        "balances": [
            {
                "order": b["pole_order"]["text"],
                "amplitude": (b.get("amplitude") or {}).get("text"),
                "conditions": [
                    item["text"][:150] for item in b.get("conditions", [])[:4]
                ],
            }
            for b in a.get("balances", [])[:6]
        ],
        "fractional": [
            b["pole_order"]["text"] for b in a.get("fractional_pole_orders", [])
        ],
        "first_integral": a.get("first_integral_available"),
        "budget": tools.budget(),
        "weights": {x["id"]: x["pole_order"] for x in tools.catalog()},
        "configured": tools.explicit_auxiliary_parameters,
        "auxiliary_coefficients": {
            x["id"]: x["configurable_coefficients"] for x in tools.catalog()
        },
        "max_degree": tools.limits.max_degree,
        "attempts": attempts,
        "verified_profiles": [
            s["profile"]["text"][:160] for s in list(state.solutions.values())[:6]
        ],
    }


async def advise(
    tools: ToolExecutor,
    provider: Provider,
    menu: list[dict],
    *,
    menu_only: bool = False,
    feedback: list[dict] | None = None,
) -> ToolCall | None:
    state = tools.state
    discovery = feedback is not None
    open_search = discovery or (tools.request.open_extension and not menu_only)
    functions = [
        {
            "type": "function",
            "function": {
                "name": "choose_trial",
                "description": "Execute one listed action.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "index": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": len(menu) - 1,
                        }
                    },
                    "required": ["index"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    if open_search:
        functions.extend(
            s for s in schemas() if s["function"]["name"] == "solve_with_ansatz"
        )
    data = evidence(tools)
    template = "agent/extension.md.j2"
    if discovery:
        template = "agent/discovery.md.j2"
        functions = functions[1:]
        data["energy_enabled"] = tools.request.expand_auxiliary_search
        if stage := state.metrics.get("heuristic_stage"):
            data["heuristic_stage"] = {
                "reason": stage["reason"],
                "verified_count": len(stage["solution_ids"]),
                "coverage": stage["coverage"],
            }
        data["feedback"] = feedback[-6:]
        data["planned_spaces"] = [
            t.model_dump(exclude_defaults=True) | {"auxiliary": t.auxiliary}
            for t in tools.admissible_trials()
        ]
        data["remaining_steps"] = tools.limits.agent_steps - state.agent_steps
    else:
        data["choices"] = menu
    messages = [
        {
            "role": "system",
            "content": prompt(tools, template, open_search=open_search),
        },
        {"role": "user", "content": compact(data)},
    ]
    ceiling = tools.limits.tokens
    response_limit = 8192 if discovery else (4096 if open_search else 800)
    remaining = (
        response_limit
        if ceiling is None
        else min(
            response_limit,
            ceiling - state.tokens - len(compact([messages, functions]).encode()),
        )
    )
    wall = tools.budget()["wall_seconds"]
    # Reserve the CAS allowance (one operation if uncapped), up to half the wall budget.
    cas = tools.budget()["cas_seconds"]
    timeout = 120.0
    if wall is not None:
        reserve = min(wall / 2, cas if cas is not None else tools.limits.tool_seconds)
        timeout = min(timeout, wall - reserve)
    if remaining <= 0 or timeout < 0.1:
        await state.event(
            "discovery_stopped" if discovery else "extension_skipped",
            reason="insufficient_budget",
        )
        return None
    started = monotonic()
    try:
        async with asyncio.timeout(timeout):
            response = await provider.chat(messages, functions, max_tokens=remaining)
    finally:
        state.metrics["llm_seconds"] += monotonic() - started
    state.agent_steps += 1
    state.tokens += response.tokens
    state.model = response.model
    await state.event(
        "agent_turn",
        tool_count=len(response.tool_calls),
        tokens=response.tokens,
        model=response.model,
        finish_reason=response.finish_reason,
    )
    reason = None
    if response.finish_reason == "length":
        reason = "response_truncated"
    elif ceiling and state.tokens > ceiling:
        reason = "tokens"
    elif len(response.tool_calls) != 1:
        reason = "no_proposal" if not response.tool_calls else "multiple_proposals"
    if reason:
        if discovery:
            await state.event("discovery_stopped", reason=reason)
        return None
    return response.tool_calls[0]


def _proposal(call: ToolCall, menu_size: int, open_search: bool) -> int | SolveArgs:
    if len(call.arguments) > 2048:
        raise ValueError
    if call.name == "solve_with_ansatz" and open_search:
        trial = SolveArgs.model_validate_json(call.arguments)
        if not trial.degree or trial.operation != "solve":
            raise ValueError
        return trial
    args = json.loads(call.arguments)
    if (
        call.name != "choose_trial"
        or not isinstance(args, dict)
        or set(args) != {"index"}
    ):
        raise ValueError
    index = args["index"]
    if type(index) is not int or not 0 <= index < menu_size:
        raise ValueError
    return index


async def extend(tools: ToolExecutor, provider: Provider | None) -> None:
    state = tools.state
    if not state.resumed_from:
        await complete_hypothesis_coverage(tools, max_trials=2)
    if (
        tools.needs_reduction
        or "nonconstant" not in tools.request.target_solution_types
        or (
            tools.limits.tool_calls is not None
            and state.tool_calls >= tools.limits.tool_calls
        )
    ):
        return
    tools.operation_budget(tools.limits.tool_seconds)
    if tools.request.mode == "extended_heuristic":
        await systematic_extension(tools)
        return
    if tools.request.mode == "discovery":
        await discover(tools, provider)
        return
    menu = choices(tools)
    if not menu:
        return
    mode = tools.request.mode
    await state.event("extension_requested", mode=mode, choices=len(menu))
    if mode == "random_extension":
        index = Random(tools.request.extension_seed).randrange(len(menu))
    else:
        # One mathematical intervention. A malformed open proposal may be
        # replaced by a validated menu choice before any CAS work is started.
        open_search = tools.request.open_extension
        for menu_only in (False, True):
            try:
                if provider is None:
                    raise ProviderError("DEEPSEEK_API_KEY is missing")
                call = await advise(tools, provider, menu, menu_only=menu_only)
            except (ProviderError, TimeoutError) as error:
                await state.event(
                    "agent_provider_unavailable",
                    reason=str(error) or "adviser deadline",
                )
                return
            if call is None:
                await state.event("extension_skipped", reason="missing_single_action")
                return
            try:
                proposal = _proposal(call, len(menu), open_search and not menu_only)
            except (ValueError, RecursionError):
                steps = tools.limits.agent_steps
                if (
                    open_search
                    and not menu_only
                    and (steps is None or state.agent_steps < steps)
                ):
                    await state.event("extension_retry", reason="invalid_proposal")
                    continue
                await state.event("extension_skipped", reason="invalid_proposal")
                return
            if isinstance(proposal, SolveArgs):
                tools.selector = mode
                await tools.dispatch("solve_with_ansatz", call.arguments)
                return
            index = proposal
            break
    tools.selector = mode
    choice = menu[index]
    await state.event("extension_selected", index=index, **choice)
    if "retry" in choice:
        await tools.dispatch(
            "list_hypotheses", compact({"retry": True, "id": choice["retry"]})
        )
    else:
        await tools.dispatch("solve_with_ansatz", compact(choice["trial"]))


async def systematic_extension(tools: ToolExecutor) -> None:
    """A bounded deterministic control using the same transformation grammar."""
    trials = []
    if tools.request.expand_auxiliary_search and tools.state.analysis.get("order") in {
        1,
        2,
    }:
        trials.append(SolveArgs(auxiliary="energy", degree=1))
    orders = tools.state.analysis.get("pole_orders") or [1]
    for power, denominator in [
        (1, 1),
        (-1, 0),
        (2, 0),
        (1, 2),
        (-2, 0),
        (3, 0),
        (1, 3),
    ]:
        for entry in tools.catalog():
            weights = entry["weights"].get("polynomial", [])
            if not weights:
                continue
            degree = min(
                weights,
                key=lambda d: min(
                    abs((d - entry["pole_order"] * denominator) * power - int(p))
                    for p in orders
                ),
            )
            trials.append(
                SolveArgs(
                    auxiliary=entry["id"],
                    degree=degree,
                    profile_power=power,
                    denominator_degree=denominator,
                )
            )
    tools.selector = "extended_heuristic"
    seen = {h.get("canonical_key") for h in tools.state.hypotheses.values()}
    count = 0
    for trial in trials:
        if (
            count >= tools.limits.agent_steps
            or tools.state.tool_calls >= tools.limits.tool_calls
        ):
            break
        if tools.canonical_key(trial)[0] in seen:
            continue
        await tools.dispatch("solve_with_ansatz", trial.model_dump_json())
        count += 1


async def discover(tools: ToolExecutor, provider: Provider | None) -> None:
    """Test proposals outside the heuristic plan, feeding actual CAS outcomes back."""
    state = tools.state
    if provider is None:
        await state.event(
            "agent_provider_unavailable", reason="DEEPSEEK_API_KEY is missing"
        )
        return
    excluded = {tools.canonical_key(t)[0] for t in tools.admissible_trials()}
    excluded.update(h.get("canonical_key") for h in state.hypotheses.values())
    feedback = []
    tools.selector = "discovery"
    await state.event("extension_requested", mode="discovery", choices=0)
    while state.agent_steps < tools.limits.agent_steps:
        if state.tool_calls >= tools.limits.tool_calls:
            return
        tools.operation_budget(tools.limits.tool_seconds)
        try:
            call = await advise(tools, provider, [], feedback=feedback)
        except (ProviderError, TimeoutError) as error:
            await state.event(
                "agent_provider_unavailable", reason=str(error) or "adviser deadline"
            )
            return
        if call is None:
            return
        try:
            trial = _proposal(call, 0, True)
            if not isinstance(trial, SolveArgs):
                raise ValueError
        except (ValueError, RecursionError):
            item = {"status": "invalid_proposal"}
        else:
            key = tools.canonical_key(
                trial.model_copy(update={"elimination": "default"})
            )[0]
            item = {"trial": trial.model_dump(exclude_defaults=True)}
            law = REGISTRY.get(trial.auxiliary)
            weights = [
                law.element_weight(term.q, term.velocity, term.log_derivative)
                for term in trial.basis
                if law is not None
            ]
            if key in excluded:
                item["status"] = "already_planned_or_attempted"
            elif (
                weights
                and max(weights) > trial.degree
                and not (
                    trial.auxiliary == "riccati"
                    and (
                        "a" in trial.coefficients
                        or "a" in tools.auxiliary_parameters.get("riccati", {})
                    )
                )
            ):
                # A configured Riccati law can degenerate to a linear
                # velocity. Only the worker resolves symbolic parameters.
                item.update(status="basis_exceeds_degree", weights=weights)
            else:
                before = len(state.hypotheses)
                result = await tools.dispatch(call.name, call.arguments)
                item["status"] = result["status"]
                if len(state.hypotheses) > before:
                    excluded.add(key)
                    h = next(reversed(state.hypotheses.values()))
                    if reason := h.get("result", {}).get("reason"):
                        item["reason"] = reason[:240]
                    item.update(
                        id=h["id"],
                        status=h["branch_status"],
                        new_profiles=h.get("new_profiles", 0),
                    )
                else:
                    item.update(
                        {
                            k: result[k]
                            for k in ("code", "hint", "allowed_coefficients")
                            if k in result
                        }
                    )
        await state.event("discovery_feedback", **item)
        if item in feedback and "id" not in item:
            await state.event("discovery_stopped", reason="repeated_rejection")
            return
        feedback.append(item)
    await state.event("discovery_stopped", reason="agent_steps")
