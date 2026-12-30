import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from sema.agent.state import ResearchState
from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.config import Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.deepseek import DeepSeek
from sema.llm.fake import FakeProvider
from sema.reporting.renderer import markdown

FISHER = Path("tests/fixtures/fisher-fixed-phase.json")


def capture(events):
    async def emit(*event):
        events.append(event)

    return emit


async def discard(*_):
    pass


def test_protocol_rejects_a_verified_candidate_with_nonzero_residual():
    state = ResearchState(discard)
    invalid = {
        "status": "verified",
        "candidates": [
            {
                "verification": {
                    "status": "verified",
                    "residual": {
                        "text": "1",
                        "latex": "1",
                        "ast": {"op": "rational", "numerator": "1", "denominator": "1"},
                    },
                },
            }
        ],
    }
    with pytest.raises(ValueError, match="inconsistent verification result"):
        state.store_candidates("example", invalid)
    assert state.candidates == state.solutions == {}


def test_deterministic_worker_and_report():
    request = ResearchRequest.model_validate_json(FISHER.read_bytes())
    events = []
    status, reason = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            capture(events),
            MathProcess(),
            None,
        )
    )
    assert status == "completed"
    state = events[-1][2]
    assert any(
        item["type"] == "nonconstant"
        and item["verification"]["residual"]["text"] == "0"
        for item in state["solutions"]
    )
    result = markdown(
        {
            "id": "test",
            "status": status,
            "reason": reason,
            "input": request.model_dump(),
            "research": state,
        }
    )
    assert "coefficient system" in result
    assert "Nonconstant" in result


def test_fake_harness_deduplicates_recovers_and_uses_only_proofs():
    request = ResearchRequest.model_validate(
        {
            **json.loads(FISHER.read_bytes()),
            "mode": "agent",
            "editorial_review": True,
            "expand_auxiliary_search": False,
        }
    )
    provider = FakeProvider(
        [
            StructuredResponse(
                tool_calls=(
                    ToolCall("catalog", "list_simplest_equations", "{}"),
                    ToolCall("hypotheses", "list_hypotheses", "{}"),
                    ToolCall("x", "missing", "{}"),
                    ToolCall("a", "solve_with_ansatz", "["),
                    ToolCall("b", "solve_with_ansatz", '{"degree":0}'),
                ),
                tokens=90,
                model="fake-model",
            ),
            StructuredResponse(
                tool_calls=(
                    ToolCall(
                        "c", "solve_with_ansatz", '{"degree":0,"auxiliary":"logistic"}'
                    ),
                    ToolCall("d", "solve_with_ansatz", '{"degree":2}'),
                ),
                tokens=94,
            ),
            StructuredResponse(
                content="An incorrect claim about the solutions.", tokens=45
            ),
            StructuredResponse(
                content=json.dumps(
                    {
                        "reduction": "The traveling wave gives a profile equation.",
                        "balance": "The leading pole order is two.",
                        "method": "The coefficient system is solved for a logistic polynomial.",
                        "outcome": "The verified formulas are listed below.",
                    }
                ),
                tokens=200,
                model="fake-writer",
            ),
        ]
    )
    events = []
    status, _ = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            capture(events),
            MathProcess(),
            provider,
        )
    )
    assert status == "completed"
    assert [payload["code"] for kind, payload, _ in events if kind == "tool_error"] == [
        "unknown_tool",
        "invalid_arguments",
    ]
    assert sum(kind == "hypothesis_duplicate" for kind, _, _ in events) == 1
    state = events[-1][2]
    assert len(state["hypotheses"]) == 3
    assert state["hypothesis_coverage"] == {
        "required": 2,
        "evaluated": 2,
        "reason": None,
    }
    assert any(kind == "coverage_hypothesis_selected" for kind, _, _ in events)
    assert any(item["type"] == "nonconstant" for item in state["solutions"])
    assert state["usage"] == {
        "agent_steps": 3,
        "tool_calls": 8,
        "tokens": 429,
        "model": "fake-model",
    }
    assert [
        message["tool_call_id"]
        for message in provider.requests[1][0]
        if message["role"] == "tool"
    ] == [
        "catalog",
        "hypotheses",
        "x",
        "a",
        "b",
    ]
    later_messages, later_tools, _ = provider.requests[2]
    inspections = json.loads(later_messages[1]["content"])["inspections"]
    assert set(inspections) == {"list_simplest_equations", "list_hypotheses"}
    assert not set(inspections).intersection(
        tool["function"]["name"] for tool in later_tools
    )
    first_messages, _, _ = provider.requests[0]
    guide = first_messages[0]["content"]
    assert first_messages[0]["role"] == "system"
    assert "Q' = Q^2 - Q" in guide
    assert "A fractional p cannot be rounded" in guide
    assert "weierstrass:" not in guide
    assert "log_derivative family uses" in guide
    writer_messages, writer_tools, _ = provider.requests[-1]
    assert writer_tools == []
    assert "incorrect claim" not in writer_messages[1]["content"]
    draft = writer_messages[1]["content"]
    assert "## 1. Problem statement" in draft
    assert "## 4. Construction of exact solutions" in draft
    assert r"\mathcal{R} \equiv 0" in draft
    assert draft.count("**Nonconstant particular solution") == 1
    assert draft.count("**Constant particular solution") == 2
    assert state["report_narrative"]["status"] == "written"
    assert state["report_narrative"]["model"] == "fake-writer"


def test_agent_reports_coverage_shortfall_for_equivalent_logistic_trials():
    request = ResearchRequest.model_validate(
        {
            "mode": "agent",
            "equation": {
                "kind": "ode",
                "dependent": "y",
                "independent": ["z"],
                "expression": "y1 - y**2 + y",
            },
            "target_solution_types": ["nonconstant"],
            "auxiliary_equations": ["logistic"],
            "search_budget": {"max_degree": 1},
        }
    )
    provider = FakeProvider(
        [
            StructuredResponse(
                tool_calls=(
                    ToolCall("poly", "solve_with_ansatz", '{"degree":1}'),
                    ToolCall(
                        "log",
                        "solve_with_ansatz",
                        '{"degree":1,"family":"log_derivative"}',
                    ),
                    ToolCall("finish", "finish_research", "{}"),
                )
            )
        ]
    )
    events = []
    result = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            capture(events),
            MathProcess(),
            provider,
        )
    )
    assert result == ("completed", "hypothesis_coverage_limited")
    research = events[-1][2]
    assert len(research["hypotheses"]) == 1
    assert any(event[0] == "hypothesis_duplicate" for event in events)
    assert research["hypothesis_coverage"] == {
        "required": 2,
        "evaluated": 1,
        "reason": "allowed_trials_exhausted",
    }


def test_agent_budget_and_missing_configuration():
    request = ResearchRequest.model_validate(
        {
            **json.loads(FISHER.read_bytes()),
            "mode": "agent",
            "search_budget": {"tokens": 1},
            "expand_auxiliary_search": False,
        }
    )
    provider = FakeProvider([])
    limits = Settings().limits(request.search_budget)
    assert asyncio.run(conduct(request, limits, discard, MathProcess(), provider)) == (
        "budget_exhausted",
        "tokens",
    )
    assert provider.requests == []
    status, reason = asyncio.run(conduct(request, limits, discard, MathProcess(), None))
    assert status == "failed"
    assert "DEEPSEEK_API_KEY" in reason


@pytest.mark.parametrize("cancel", [False, True])
def test_real_process_is_reaped_on_timeout_and_cancel(monkeypatch, cancel):
    launch = asyncio.create_subprocess_exec
    processes = []

    async def slow_process(*args, **kwargs):
        process = await launch(
            sys.executable, "-c", "__import__('time').sleep(60)", **kwargs
        )
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_process)

    async def run():
        task = asyncio.create_task(MathProcess()({}, 5 if cancel else 0.2))
        if cancel:
            while not processes:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task)["status"] == "timeout"
        assert processes and processes[0].returncode is not None

    asyncio.run(run())


@pytest.mark.parametrize(
    ("base_url", "model", "reasoning_options"),
    [
        (
            "https://api.deepseek.com",
            "deepseek-flash",
            {"thinking": {"type": "disabled"}},
        ),
        (
            "https://polza.ai/api/v1",
            "deepseek/deepseek-v4.1-flash",
            {"reasoning": {"effort": "none"}},
        ),
    ],
)
def test_deepseek_openai_tool_call_wire_format(base_url, model, reasoning_options):
    def send(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert str(request.url) == base_url + "/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model"] == model
        assert {key: body[key] for key in ("thinking", "reasoning") if key in body} == (
            reasoning_options
        )
        assert body["max_tokens"] == 120
        assert body["messages"][-1]["tool_call_id"] == "previous"
        return httpx.Response(
            200,
            json={
                "model": "provider-model",
                "usage": {"total_tokens": 57},
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call1",
                                    "type": "function",
                                    "function": {
                                        "name": "finish_research",
                                        "arguments": "{}",
                                    },
                                },
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )

    provider = DeepSeek(
        "test-key",
        base_url,
        model,
        transport=httpx.MockTransport(send),
    )
    result = asyncio.run(
        provider.chat(
            [{"role": "tool", "tool_call_id": "previous", "content": "{}"}],
            [],
            max_tokens=120,
        )
    )
    assert result.tool_calls == (ToolCall("call1", "finish_research", "{}"),)
    assert result.tokens == 57
    assert result.model == "provider-model"


def test_agent_can_select_a_symbolic_reduction_for_a_pde_without_input_phase():
    request = ResearchRequest.model_validate(
        {
            **json.loads(Path("benchmarks/fisher.json").read_bytes()),
            "mode": "agent",
            "expand_auxiliary_search": False,
        }
    )
    assert request.equation.traveling_wave is None
    provider = FakeProvider(
        [
            StructuredResponse(
                tool_calls=(ToolCall("phase", "select_traveling_wave", "{}"),),
                tokens=30,
            ),
            StructuredResponse(
                tool_calls=(
                    ToolCall("first", "solve_with_ansatz", '{"degree":1}'),
                    ToolCall("second", "solve_with_ansatz", '{"degree":2}'),
                ),
                tokens=45,
            ),
            StructuredResponse(
                tool_calls=(ToolCall("finish", "finish_research", "{}"),),
                tokens=15,
            ),
        ]
    )
    events = []
    status, reason = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            capture(events),
            MathProcess(),
            provider,
        )
    )
    assert (status, reason) == ("completed", "finish_research")
    first_messages, first_tools, _ = provider.requests[0]
    assert "select_traveling_wave" in [item["function"]["name"] for item in first_tools]
    assert (
        json.loads(first_messages[1]["content"])["analysis_status"]
        == "reduction_required"
    )
    research = events[-1][2]
    assert research["analysis"]["selected_wave"] == {
        "origin": "agent",
        "coefficients": {"k": "k", "omega": "omega"},
        "unknowns": ["k", "omega"],
    }
    assert research["analysis"]["pole_orders"] == [1, 2]
    assert len(research["solutions"]) == 8
    assert all(
        solution["verification"]["residual"]["text"] == "0"
        for solution in research["solutions"]
    )


def test_worker_preserves_large_symbolic_records(monkeypatch, capsys):
    import io
    import sys

    from sema.application import worker

    record = {
        "status": "inconclusive",
        "unresolved_systems": [{"trace": "x" * 4_000_001}],
    }
    monkeypatch.setattr(worker, "execute", lambda payload, timer: record)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    worker.main()
    assert worker.json.loads(capsys.readouterr().out) == record
