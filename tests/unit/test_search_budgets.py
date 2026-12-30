from contextlib import nullcontext

import pytest
import sympy as sp

from sema.application.contracts import SearchBudget
from sema.config import Settings
from sema.mathematics.algebraic_solver import solve


def test_search_limits_and_smaller_experiment_budgets(monkeypatch: pytest.MonkeyPatch):
    for key in (
        "RUN_SECONDS",
        "TOOL_SECONDS",
        "AGENT_STEPS",
        "TOOL_CALLS",
        "AGENT_TOKENS",
    ):
        monkeypatch.delenv(f"MAX_{key}", raising=False)
    settings = Settings(_env_file=None)
    limits = settings.limits(SearchBudget())
    assert (limits.run_seconds, limits.tool_seconds) == (86_400, 3_600)
    assert (limits.agent_steps, limits.tool_calls, limits.tokens) == (
        128,
        4096,
        4_096_000,
    )
    assert limits.cas_seconds is None

    budget = SearchBudget(
        heuristic_cas_seconds=600, cas_seconds=1200, tool_seconds=240, agent_steps=32
    )
    limited = settings.limits(budget)
    assert (limited.cas_seconds, limited.tool_seconds, limited.agent_steps) == (
        1200,
        240,
        32,
    )


def test_elimination_can_use_half_of_algebra_budget():
    durations = []

    def timer(seconds: float):
        durations.append(seconds)
        return nullcontext()

    x = sp.Symbol("x")
    solve((x - 1,), (x,), (), branch_seconds=120, operation_timer=timer)
    assert max(durations) == 60


def test_explicit_server_ceilings_still_apply():
    settings = Settings(
        _env_file=None,
        max_run_seconds=10,
        max_tool_calls=3,
        max_agent_steps=2,
        max_agent_tokens=200,
    )
    limits = settings.limits(SearchBudget(run_seconds=20, tokens=100, cas_seconds=30))
    assert (limits.run_seconds, limits.cas_seconds) == (10, 10)
    assert (limits.agent_steps, limits.tool_calls, limits.tokens) == (2, 3, 100)


def test_resume_entire_algebra_queue():
    from sema.mathematics.algebraic_solver import Branch

    x = sp.Symbol("x")
    remaining = tuple(Branch((), (), (), {x: sp.Integer(i)}) for i in range(400))
    result = solve((), (x,), (), remaining=remaining)
    assert not result.unresolved
    assert {b.values[x] for b in result.branches} == set(range(400))
