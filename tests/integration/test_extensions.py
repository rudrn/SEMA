"""Checkpoint selection and attribution. All model responses are local."""

import asyncio
import json

import pytest
import sympy as sp

from sema.agent.state import ResearchState
from sema.application.contracts import ResearchRequest
from sema.application.research import conduct
from sema.application.worker import execute
from sema.bootstrap import running_manager
from sema.config import Limits, Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.solution_identity import solution_identity
from sema.tools.executor import BudgetExhausted, ToolExecutor
from sema.utils.serialization import math_json


def problem(mode, **updates):
    return ResearchRequest.model_validate(
        {
            "mode": mode,
            "equation": {
                "name": "hidden-label",
                "kind": "ode",
                "expression": "y1+y-y**2",
                "dependent": "y",
                "independent": ["z"],
            },
            "expand_auxiliary_search": True,
            "target_solution_types": ["nonconstant"],
            "search_budget": {"tool_calls": 1, "max_degree": 2},
            **updates,
        }
    )


async def worker(payload, seconds):
    if payload["action"] == "analyze":
        return math_json(execute(payload))
    return {"status": "inconsistent", "coefficient_system": []}


@pytest.mark.parametrize("large", [False, True])
def test_multistep_agent_receives_catalog_results_and_budget(monkeypatch, large):
    if large:
        original = ToolExecutor.dispatch

        async def oversized(self, name, arguments):
            result = await original(self, name, arguments)
            return {**result, "details": "x" * 100000}

        monkeypatch.setattr(ToolExecutor, "dispatch", oversized)

    async def run():
        async def emit(*_):
            pass

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("catalog", "list_hypotheses", "{}"),)
                ),
                StructuredResponse(),
            ]
        )
        await conduct(
            problem("agent"),
            Limits(60, 30, 2, 2, 256000, 4),
            emit,
            worker,
            provider,
        )
        messages, _, response_budget = provider.requests[1]
        assert response_budget == 4096
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
        assert messages[-1]["tool_call_id"] == "catalog"
        result = json.loads(messages[-1]["content"])
        assert result.get("truncated", False) is large
        if large:
            assert result["preview"]
        assert json.loads(messages[1]["content"])["remaining_steps"] == 1

    asyncio.run(run())


def test_invalid_auxiliary_coefficient_returns_actionable_feedback():
    async def run():
        async def emit(*_):
            pass

        tools = ToolExecutor(
            problem("agent"), Limits(60, 30, 2, 4, None, 2), ResearchState(emit), worker
        )
        await tools.analyze()
        result = await tools.dispatch(
            "solve_with_ansatz",
            json.dumps(
                {
                    "degree": 1,
                    "auxiliary": "riccati",
                    "coefficients": {"omega": {"mode": "solve"}},
                }
            ),
        )
        assert result["code"] == "unknown_auxiliary_coefficient"
        assert set(result["allowed_coefficients"]) == {"a", "b", "c"}
        assert "solve_for" in result["hint"]
        assert not tools.state.hypotheses

    asyncio.run(run())


def test_forks_share_evidence_but_do_not_credit_inherited_discoveries(tmp_path):
    async def run():
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("a", "choose_trial", '{"index":0}'),), tokens=9
                )
            ]
        )

        settings = Settings(
            _env_file=None,
            data_dir=tmp_path,
            reports_dir=tmp_path / "reports",
            max_tool_seconds=1.5,
        )
        async with running_manager(settings, provider=provider) as manager:
            initial = await manager.wait(
                (await manager.submit(problem("heuristic")))["id"]
            )
            assert initial["research"]["solutions"]
            checkpoint = {**initial["research"], "resumed_from": initial["id"]}
            selected = []
            for mode in (
                "random_extension",
                "llm_extension",
                "random_extension",
                "heuristic",
                "llm_extension",
            ):
                row = await manager.submit(problem(mode), checkpoint=checkpoint)
                report = await manager.report_document(await manager.wait(row["id"]))
                assert report["status"] == "budget_exhausted"
                research = report["research"]
                assert research["hypotheses"][0] == initial["research"]["hypotheses"][0]
                metrics = research["metrics"]
                assert metrics["new_hypotheses_executed"] == 1
                assert metrics["new_verified_profiles"] == len(
                    research["solutions"]
                ) - len(initial["research"]["solutions"])
                assert (
                    sum(metrics["new_families_by"].values())
                    == metrics["new_canonical_families"]
                )
                assert all(
                    s["verification"]["residual"]["text"] == "0"
                    for s in research["solutions"]
                )
                if mode == "random_extension":
                    selected.append(research["hypotheses"][-1]["trial_key"])
                if mode == "llm_extension":
                    if len(provider.requests) == 1:
                        assert metrics["model_participated"]
                        assert metrics["hypotheses_executed_by"] == {mode: 1}
                    else:
                        assert (
                            metrics["effective_mode"] == "llm_extension_with_fallback"
                        )
                        assert metrics["provider_failure"]
                        assert metrics["hypotheses_executed_by"] == {"heuristic": 1}
            assert len(set(selected)) == 1
            assert len(provider.requests) == 2
            assert "hidden-label" not in str(provider.requests)
            assert (
                len(json.loads(provider.requests[0][0][1]["content"])["attempts"]) == 1
            )

    asyncio.run(run())


@pytest.mark.parametrize("index", [-1, False, 99999, "0"])
def test_invalid_choice_falls_back_without_routing_arbitrary_calls(index):
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall("a", "choose_trial", json.dumps({"index": index})),
                    )
                )
            ]
        )
        await conduct(
            problem("llm_extension"),
            Limits(10, 3, 1, 3, None, 2),
            emit,
            worker,
            provider,
        )
        assert any(k == "extension_skipped" for k, _ in events)
        assert [h["selector"] for h in events[-1][1]["hypotheses"]] == ["heuristic"] * 3

    asyncio.run(run())


@pytest.mark.parametrize("steps", [1, 2])
def test_invalid_open_proposal_can_be_replaced_before_dispatch(steps):
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("a", "solve_with_ansatz", '{"degree":-1}'),),
                    tokens=11,
                ),
                StructuredResponse(
                    tool_calls=(ToolCall("b", "choose_trial", '{"index":0}'),),
                    tokens=13,
                ),
            ]
        )
        await conduct(
            problem("llm_extension", open_extension=True),
            Limits(10, 3, steps, 3, None, 2),
            emit,
            worker,
            provider,
        )
        assert len(provider.requests) == steps
        hypotheses = events[-1][1]["hypotheses"]
        assert len(hypotheses) == 3
        assert hypotheses[-1]["selector"] == (
            "heuristic" if steps == 1 else "llm_extension"
        )
        if steps == 2:
            assert any(k == "extension_retry" for k, _ in events)
            assert [f["function"]["name"] for f in provider.requests[1][1]] == [
                "choose_trial"
            ]
            assert events[-1][1]["usage"]["tokens"] == 24

    asyncio.run(run())


def test_custom_proposal_passes_through_dispatch_and_worker():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        proposal = {
            "auxiliary": "riccati",
            "degree": 1,
            "basis": [{}, {"q": 1}],
            "coefficients": {"c": {"mode": "solve"}},
        }
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall("a", "solve_with_ansatz", json.dumps(proposal)),
                    )
                )
            ]
        )
        await conduct(
            problem("llm_extension", open_extension=True),
            Limits(10, 3, 1, 3, None, 2),
            emit,
            worker,
            provider,
        )
        h = events[-1][1]["hypotheses"][-1]
        messages, _, response_budget = provider.requests[0]
        assert response_budget == 4096
        names = json.loads(messages[1]["content"])["auxiliary_coefficients"]
        assert "c" in names["riccati"]
        assert "a0" not in names["riccati"]
        assert h["selector"] == "llm_extension"
        assert h["trial"]["coefficients"] == proposal["coefficients"]
        assert h["result"]["status"] == "inconsistent"

    asyncio.run(run())


def test_cas_limit_does_not_consume_pending_hypothesis():
    async def run():
        async def discard(*_):
            pass

        state = ResearchState(discard)
        tools = ToolExecutor(
            problem("heuristic"), Limits(10, 3, 1, 4, None, 2, 6), state, worker
        )
        await tools.analyze()
        before = tools.pending_trials()
        state.metrics["cas_seconds"] = 6

        with pytest.raises(BudgetExhausted, match="cas_time"):
            await tools.dispatch("solve_with_ansatz", '{"degree":1}')
        assert before == tools.pending_trials()
        assert not state.hypotheses

    asyncio.run(run())


def test_product_guards_do_not_hide_distinct_domains():
    x, y, z = sp.symbols("x y z", real=True)

    def identity(guards, exclusions):
        return solution_identity(
            {
                "verification": {"conditions": guards},
                "profile": z,
                "interval": None,
                "coordinate_exclusions": exclusions,
                "parameter_relations": [],
            },
            z,
            z,
            "riccati",
        )

    common = identity([sp.Ne(x * y, 0)], [x * y])
    assert common == identity([sp.Ne(x, 0), sp.Ne(y, 0)], [y, x])
    assert common != identity([sp.Ne(x, 0)], [x])


def test_read_only_model_turn_is_not_a_model_search(tmp_path):
    async def run():
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("read", "analyze_equation", "{}"),), tokens=7
                )
            ]
        )
        settings = Settings(
            _env_file=None, data_dir=tmp_path, reports_dir=tmp_path / "reports"
        )
        async with running_manager(settings, provider=provider, math=worker) as manager:
            request = problem(
                "agent", search_budget={"tool_calls": 2, "agent_steps": 1}
            )
            row = await manager.submit(request)
            archived = await manager.report_document(await manager.wait(row["id"]))
            metrics = archived["research"]["metrics"]
            assert metrics["model_responded"]
            assert not metrics["model_participated"]
            assert metrics["effective_mode"] == "agent_with_fallback"
            assert metrics["hypotheses_executed_by"] == {"heuristic": 1}

    asyncio.run(run())


def test_retry_selected_from_saved_system_is_not_a_new_catalog_scan():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        async def math(payload, seconds):
            if payload["action"] == "solve":
                return {"status": "timeout"}
            return await worker(payload, seconds)

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("pick", "choose_trial", '{"index":0}'),)
                )
            ]
        )
        await conduct(
            problem("llm_extension"), Limits(10, 3, 1, 3, None, 2), emit, math, provider
        )
        attempts = events[-1][1]["hypotheses"]
        assert attempts[-1]["retry_of"] == attempts[0]["id"]
        assert attempts[-1]["trial"]["elimination"] == "reverse"
        assert attempts[-1]["selector"] == "llm_extension"

    asyncio.run(run())


def test_discovery_rejects_catalog_trials_and_adapts_to_cas():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, payload, state))

        def propose(**options):
            return StructuredResponse(
                tool_calls=(
                    ToolCall(
                        "a",
                        "solve_with_ansatz",
                        json.dumps({"degree": 1, "auxiliary": "riccati", **options}),
                    ),
                )
            )

        provider = FakeProvider(
            [
                propose(elimination="reverse"),
                propose(auxiliary="weierstrass", basis=[{}, {"q": 1}]),
                propose(coefficients={"a": {"mode": "solve"}, "c": {"mode": "free"}}),
                StructuredResponse(),
            ]
        )
        await conduct(
            problem("discovery"),
            Limits(60, 10, 4, 5, 256000, 2),
            emit,
            worker,
            provider,
        )
        assert len(provider.requests) == 4
        messages, schemas, _ = provider.requests[-1]
        assert [s["function"]["name"] for s in schemas] == ["solve_with_ansatz"]
        data = json.loads(messages[1]["content"])
        assert data["planned_spaces"]
        assert data["feedback"][1]["weights"] == [0, 2]
        assert [f["status"] for f in data["feedback"]] == [
            "already_planned_or_attempted",
            "basis_exceeds_degree",
            "inconsistent",
        ]
        assert [h["selector"] for h in events[-1][2]["hypotheses"]] == [
            "heuristic",
            "heuristic",
            "discovery",
            "heuristic",
            "heuristic",
        ]

    asyncio.run(run())


def test_jacobi_sn_alias_requires_matching_law():
    from sema.application.trial import SolveArgs
    from sema.tools.hypothesis_identity import canonical_law

    trial = SolveArgs(
        auxiliary="jacobi", degree=1, coefficients={"m": {"mode": "solve"}}
    )
    sn = trial.model_copy(update={"jacobi_form": "sn"})

    def key(item, config):
        return canonical_law(item, config, rescale_phase=False)[0]

    assert key(trial, {}) == key(sn, {})
    for config in ({"p0": "2"}, {"cn_modulus": "1/2"}, {"dn_modulus": "1/2"}):
        assert key(trial, config) != key(sn, config)


def test_discovery_records_truncation_and_resumes_coverage():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, payload, state))

        provider = FakeProvider([StructuredResponse(finish_reason="length")])
        await conduct(
            problem("discovery"),
            Limits(60, 10, 4, 3, 256000, 2),
            emit,
            worker,
            provider,
        )
        assert provider.requests[0][-1] == 8192
        assert any(
            k == "discovery_stopped" and p["reason"] == "response_truncated"
            for k, p, _ in events
        )
        assert [h["selector"] for h in events[-1][2]["hypotheses"]] == ["heuristic"] * 3

    asyncio.run(run())


def test_agent_controls_scope_and_returns_to_direct_action_after_feedback():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, payload, state))

        class AdaptiveProvider(FakeProvider):
            async def chat(self, messages, tools, *, max_tokens):
                self.requests.append((messages, tools, max_tokens))
                assert "search_batch" in {t["function"]["name"] for t in tools}
                if len(self.requests) == 1:
                    call = ToolCall(
                        "batch",
                        "search_batch",
                        json.dumps(
                            {
                                "count": 2,
                                "auxiliaries": ["jacobi"],
                                "degree": 1,
                                "stop_on": "unresolved",
                                "cas_seconds": 0.5,
                            }
                        ),
                    )
                elif len(self.requests) == 2:
                    observation = json.loads(messages[-1]["content"])
                    assert observation["reason"] == "unresolved"
                    assert len(observation["results"]) == 1
                    h = observation["results"][0]
                    assert (
                        h["id"] in json.loads(messages[1]["content"])["unresolved_ids"]
                    )
                    assert h["trial"]["auxiliary"] == "jacobi"
                    call = ToolCall(
                        "focus",
                        "solve_with_ansatz",
                        '{"auxiliary":"riccati","degree":1}',
                    )
                else:
                    call = ToolCall("done", "finish_research", "{}")
                return StructuredResponse(tool_calls=(call,))

        durations = []

        async def math(payload, seconds):
            if payload["action"] != "analyze":
                durations.append(seconds)
                if len(durations) == 1:
                    return {"status": "inconclusive", "unresolved_branches": 1}
            return await worker(payload, seconds)

        provider = AdaptiveProvider([])
        await conduct(
            problem("agent"), Limits(60, 20, 6, 5, None, 2), emit, math, provider
        )
        assert durations[0] <= 0.5 < durations[1]
        assert [h["selector"] for h in events[-1][2]["hypotheses"]] == [
            "agent_batch",
            "agent",
            "heuristic",
        ]
        assert any(
            k == "agent_handoff" and p["reason"] == "finish_research"
            for k, p, _ in events
        )

    asyncio.run(run())


def test_batch_validates_ids_and_does_not_repeat_or_lose_scope():
    async def run():
        async def emit(*_):
            pass

        tools = ToolExecutor(
            problem("agent"),
            Limits(60, 10, 5, 12, None, 2),
            ResearchState(emit),
            worker,
        )
        await tools.analyze()
        invalid = await tools.dispatch("search_batch", '{"count": 200}')
        assert invalid["status"] == "error"
        arguments = '{"count": 1, "auxiliaries":["jacobi"], "families":["polynomial"], "degree":1}'
        first = await tools.dispatch("search_batch", arguments)
        second = await tools.dispatch("search_batch", arguments)
        assert len(first["results"]) == len(second["results"]) == 1
        assert first["results"][0]["id"] != second["results"][0]["id"]
        assert tools.selector == "agent"
        invalid = await tools.dispatch(
            "list_hypotheses", json.dumps({"id": "0" * 24, "retry": True})
        )
        assert invalid["code"] == "unknown_hypothesis"
        assert invalid["recent_ids"] == list(tools.state.hypotheses)
        assert len(tools.state.hypotheses) == 2

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["agent", "discovery", "llm_extension"])
def test_method_reaches_every_research_provider_without_oracles(mode):
    async def run():
        async def emit(*_):
            pass

        provider = FakeProvider([StructuredResponse()])
        await conduct(
            problem(mode),
            Limits(60, 10, 1, 4, 256000, 3),
            emit,
            worker,
            provider,
        )
        messages, functions, _ = provider.requests[0]
        assert messages[0]["role"] == "system"
        guide = messages[0]["content"]
        for concept in (
            "(2.18)",
            "(2.19)",
            "(2.20)",
            "2012, §2",
            "2022, §§1–8",
            "j*(Q^(j+1)-Q^j)",
            "A(Q)+V B(Q)",
            "(dF/dxi)^2=E(F)",
            "(dxi/dz)^2=P(F)",
            "not implemented here",
        ):
            assert concept in guide
        assert guide.count("## Simplest-equation method") == 1
        assert "hidden-label" not in str(messages)
        assert not any(
            word in guide.lower() for word in ("fisher", "kuramoto", "benchmark")
        )
        names = {f["function"]["name"] for f in functions}
        if mode == "agent":
            assert "search_batch" in names
        else:
            assert names == (
                {"solve_with_ansatz"} if mode == "discovery" else {"choose_trial"}
            )

    asyncio.run(run())


def test_discovery_new_run_has_no_previous_tool_history():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall(
                            "private-call",
                            "solve_with_ansatz",
                            json.dumps(
                                {
                                    "auxiliary": "riccati",
                                    "degree": 1,
                                    "denominator_degree": 3,
                                }
                            ),
                        ),
                    )
                ),
                StructuredResponse(),
                StructuredResponse(),
            ]
        )
        for _ in range(2):
            await conduct(
                problem("discovery"),
                Limits(60, 10, 2, 5, 256000, 2),
                emit,
                worker,
                provider,
            )
        first, followup, fresh = [
            json.loads(messages[1]["content"]) for messages, _, _ in provider.requests
        ]
        assert first["feedback"] == fresh["feedback"] == []
        assert followup["feedback"][0]["trial"]["denominator_degree"] == 3
        assert [x["trial"] for x in first["attempts"]] == [
            x["trial"] for x in fresh["attempts"]
        ]
        assert all("resumed_from" not in snapshot for _, snapshot in events)

    asyncio.run(run())


def transformed(expression, **options):
    trial = {"degree": 1, **options}
    return execute(
        {
            "action": "solve",
            "equation": {
                "kind": "ode",
                "dependent": "y",
                "independent": ["z"],
                "expression": expression,
            },
            "trial": trial,
            "degree": 1,
            "auxiliary": trial["auxiliary"],
        }
    )


@pytest.mark.parametrize(
    "coefficients",
    [{}, {"c0": {"mode": "free"}, "c2": {"mode": "solve"}, "c6": {"mode": "solve"}}],
)
def test_energy_quadrature_recovers_both_orientations(coefficients):
    from sema.mathematics.simplest_equations import Q
    from sema.utils.serialization import decode

    r = transformed("y2+y+y**5", auxiliary="energy", coefficients=coefficients)
    assert r["status"] == "verified"
    assert {c["quadrature"]["orientation"] for c in r["candidates"]} == {-1, 1}
    z = sp.Symbol("z", real=True)
    for c in r["candidates"]:
        h = c["implicit_auxiliary"]["polynomial"]
        assert sp.expand(h.diff(Q) + 2 * Q + 2 * Q**5) == 0
        assert h.subs(Q, 0).free_symbols
        assert c["verification"]["residual"] == 0
        y = decode(math_json(c["profile"])["ast"])
        assert sp.expand(y.diff(z, 2) + y + y**5) == 0


def test_energy_does_not_ignore_damping_or_unsupported_degree():
    for expr in ["y2+y1+y", "y2+y**8"]:
        assert transformed(expr, auxiliary="energy")["status"] == "unsupported"


@pytest.mark.parametrize("options", [{"profile_power": -1}, {"denominator_degree": 1}])
def test_rational_profile_verified_with_exclusions(options):
    result = transformed("y1+y**2-1", auxiliary="riccati", **options)
    assert result["status"] == "verified"
    for c in result["candidates"]:
        y = c["profile"]
        assert c["coordinate_exclusions"]
        assert (
            sp.cancel((y.diff(sp.Symbol("z", real=True)) + y**2 - 1).rewrite(sp.exp))
            == 0
        )


def test_extended_control_runs_without_provider():
    async def run():
        states = []

        async def emit(kind, payload, state):
            states.append(state)

        provider = FakeProvider([])
        await conduct(
            problem("extended_heuristic"),
            Limits(60, 10, 2, 6, 256000, 2),
            emit,
            worker,
            provider,
        )
        assert not provider.requests
        assert [h["selector"] for h in states[-1]["hypotheses"]] == [
            "heuristic"
        ] * 2 + ["extended_heuristic"] * 2 + ["heuristic"] * 2

    asyncio.run(run())


def test_transformed_hypotheses_keep_distinct_cache_keys():
    from sema.application.trial import SolveArgs

    async def emit(*_):
        pass

    tools = ToolExecutor(
        problem("discovery"),
        Limits(60, 10, 2, 6, 256000, 2),
        ResearchState(emit),
        worker,
    )
    trials = [
        SolveArgs(auxiliary="riccati", degree=1, **options)
        for options in (
            {},
            {"profile_power": -1},
            {"profile_power": 2},
            {"denominator_degree": 1},
            {"denominator_degree": 2},
        )
    ]
    assert len({tools.canonical_key(t)[0] for t in trials}) == len(trials)
    assert len({tools.trial_key(t) for t in trials}) == len(trials)


def test_energy_uses_given_first_order_law_without_extra_constant():
    r = transformed("y1**2+y**8-1", auxiliary="energy")
    assert r["status"] == "verified"
    for c in r["candidates"]:
        assert not any(s.name == "Cint" for s in c["profile"].free_symbols)
        assert c["verification"]["residual"] == 0


def test_degenerate_riccati_weight_is_checked_after_configuration():
    options = dict(
        auxiliary="riccati",
        degree=1,
        coefficients={
            "a": {"mode": "fixed", "value": 0},
            "b": {"mode": "solve"},
            "c": {"mode": "solve"},
        },
        basis=[{"q": 1}, {"velocity": 1}],
    )

    async def run():
        events = []

        async def emit(kind, payload, state):
            if kind == "discovery_feedback":
                events.append(payload)

        async def actual(payload, seconds):
            if payload.get("trial", {}).get("basis"):
                return math_json(execute(payload))
            return await worker(payload, seconds)

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall("test", "solve_with_ansatz", json.dumps(options)),
                    )
                )
            ]
        )
        await conduct(
            problem("discovery"),
            Limits(60, 10, 1, 3, 256000, 2),
            emit,
            actual,
            provider,
        )
        assert events[0]["status"] == "inconsistent"
        assert "id" in events[0]

    asyncio.run(run())


@pytest.mark.parametrize("available", [True, False])
def test_heuristic_stage_persisted_before_model(monkeypatch, available):
    async def run():
        now = [0.0]
        monkeypatch.setattr("sema.tools.executor.monotonic", lambda: now[0])
        events = []
        trial = {"auxiliary": "riccati", "degree": 1, "denominator_degree": 1}
        proposal = StructuredResponse(
            tool_calls=(ToolCall("test", "solve_with_ansatz", json.dumps(trial)),)
        )
        provider = FakeProvider([proposal] if available else [])

        async def emit(kind, payload, snapshot):
            if kind == "heuristic_stage_finished":
                assert not provider.requests
            events.append((kind, payload, snapshot))

        async def math(payload, seconds):
            now[0] += 1
            if payload["action"] == "analyze" or now[0] == 2:
                return math_json(execute(payload))
            return {"status": "inconsistent", "coefficient_system": []}

        req = problem(
            "heuristic_then_agent",
            search_budget={"cas_seconds": 8, "heuristic_cas_seconds": 5},
        )
        status = await conduct(
            req, Limits(60, 10, 1, 16, 256000, 2, 8), emit, math, provider
        )
        assert status == ("budget_exhausted", "heuristic_cas_time")
        stage = next(s for k, _, s in events if k == "heuristic_stage_finished")
        assert len(stage["hypotheses"]) == 4
        assert all(h["selector"] == "heuristic" for h in stage["hypotheses"])
        final = events[-1][2]
        assert stage["solutions"] and stage["solutions"] == final["solutions"]
        assert final["metrics"]["heuristic_stage"]["solution_ids"] == [
            s["id"] for s in stage["solutions"]
        ]
        data = json.loads(provider.requests[0][0][1]["content"])
        assert data["budget"]["cas_seconds"] == 3
        assert data["heuristic_stage"]["verified_count"] == len(stage["solutions"])
        if available:
            assert final["hypotheses"][-1]["selector"] == "discovery"
            assert len(final["hypotheses"]) == 5
        else:
            assert any(k == "agent_provider_unavailable" for k, _, _ in events)

    asyncio.run(run())


def test_heuristic_first_never_exceeds_global_limit():
    async def run():
        async def emit(*_):
            pass

        provider = FakeProvider([])
        status = await conduct(
            problem("heuristic_then_agent"),
            Limits(60, 10, 1, 1, 256000, 2),
            emit,
            worker,
            provider,
        )
        assert status == ("budget_exhausted", "tool_calls")
        assert not provider.requests

    asyncio.run(run())


def test_default_search_finishes_catalog_then_accepts_model_stop():
    async def run():
        events = []

        async def emit(kind, payload, snapshot):
            events.append(kind)

        provider = FakeProvider([StructuredResponse()])
        req = problem("heuristic_then_agent", search_budget={})
        limits = Settings(_env_file=None).limits(req.search_budget)
        status = await conduct(req, limits, emit, worker, provider)
        assert status == ("completed", "catalog_exhausted")
        assert events.index("heuristic_stage_finished") < events.index("agent_turn")
        assert "discovery_stopped" in events
        assert len(provider.requests) == 1
        data = json.loads(provider.requests[0][0][1]["content"])
        assert data["remaining_steps"] == limits.agent_steps
        assert data["budget"]["cas_seconds"] is None
        assert 0 < data["budget"]["wall_seconds"] <= limits.run_seconds

    asyncio.run(run())
