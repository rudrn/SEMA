"""Exact search oracles are confined to tests."""

import asyncio
import json

import pytest
import sympy as sp

from sema.agent.state import ResearchState
from sema.agent.strategy import complete_hypothesis_coverage
from sema.application.contracts import ResearchRequest
from sema.application.research import conduct
from sema.application.trial import SolveArgs
from sema.application.worker import execute
from sema.bootstrap import running_manager
from sema.config import Limits, Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.simplest_equations.elliptic import WeierstrassP
from sema.mathematics.solution_identity import profile_relation
from sema.tools.executor import BudgetExhausted, ToolExecutor
from sema.utils.serialization import decode, math_json


async def discard(*_):
    pass


def request(mode="heuristic", **extra):
    return ResearchRequest.model_validate(
        {
            "mode": mode,
            "equation": {
                "name": "control",
                "kind": "ode",
                "expression": "y2 - 6*y**2",
                "dependent": "y",
                "independent": ["x"],
            },
            "target_solution_types": ["nonconstant"],
            **extra,
        }
    )


async def worker(payload, _timeout):
    return math_json(execute(payload))


def test_coverage_gives_each_auxiliary_a_balanced_turn_and_reserves_time():
    async def run():
        attempts = []

        async def math(payload, seconds):
            if payload["action"] == "analyze":
                return await worker(payload, seconds)
            attempts.append((payload["auxiliary"], payload["degree"], seconds))
            return {"status": "inconsistent", "coefficient_system": []}

        spec = request(expand_auxiliary_search=True)
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(60, 8, 4, 6, None, 3, 12), state, math)
        await tools.analyze()
        with pytest.raises(BudgetExhausted, match="tool_calls"):
            await complete_hypothesis_coverage(tools)
        return attempts

    attempts = asyncio.run(run())
    assert {name for name, _, _ in attempts} == {
        "logistic",
        "riccati",
        "jacobi",
        "weierstrass",
        "cubic",
        "quartic",
    }
    assert all(weight == 2 for _, weight, _ in attempts)
    assert 1.5 < attempts[0][2] <= 2
    assert [name for name, _, _ in attempts] == [
        name for name, _, _ in asyncio.run(run())
    ]


def test_affine_riccati_and_redundant_basis_share_a_proof_key():
    spec = request()
    tools = ToolExecutor(
        spec, Limits(10, 3, 4, 12, None, 3), ResearchState(discard), worker
    )
    first = SolveArgs(auxiliary="riccati", degree=1)
    shifted = {
        "auxiliary": "riccati",
        "degree": 1,
        "basis": [{}, {"q": 1}, {"q": 1}],
        "coefficients": {
            "a": {"mode": "fixed", "value": -1},
            "b": {"mode": "fixed", "value": 2},
            "c": {"mode": "fixed", "value": 0},
        },
    }
    equal = SolveArgs.model_validate(shifted)
    assert tools.canonical_key(first)[0] == tools.canonical_key(equal)[0]
    scaled = SolveArgs.model_validate(
        {
            **shifted,
            "coefficients": {
                **shifted["coefficients"],
                "b": {"mode": "fixed", "value": 1},
            },
        }
    )
    # The ODE phase is fixed, so distinct scales cannot be merged.
    assert tools.canonical_key(first)[0] != tools.canonical_key(scaled)[0]
    protected = SolveArgs.model_validate(
        {**shifted, "basis": [{}, {"q": 1}, {"q": -1}]}
    )
    assert tools.canonical_key(first)[0] != tools.canonical_key(protected)[0]
    logistic = first.model_copy(update={"auxiliary": "logistic"})
    assert tools.canonical_key(logistic)[0] != tools.canonical_key(scaled)[0]


def test_compared_modes_share_joint_parameters_and_are_name_independent():
    async def run(mode):
        spec = request(mode)
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(10, 3, 4, 12, None, 3), state, worker)
        await tools.analyze()
        return tools.admissible_trials()

    baseline, heuristic, agent = [
        asyncio.run(run(mode)) for mode in ("baseline", "heuristic", "agent")
    ]
    assert baseline == heuristic == agent
    assert any(
        trial.auxiliary == "weierstrass"
        and set(trial.coefficients) == {"g2", "g3"}
        and {value.mode for value in trial.coefficients.values()} == {"solve"}
        for trial in baseline
    )

    async def proposed(name):
        spec = request()
        spec.equation.name = name
        steps = []

        async def emit(event, payload, _state):
            if event == "coverage_hypothesis_selected":
                steps.append(payload)

        async def fake(payload, timeout):
            return (
                await worker(payload, timeout)
                if payload["action"] == "analyze"
                else {
                    "status": "inconsistent",
                    "coefficient_system": [],
                }
            )

        status, reason = await conduct(
            spec, Limits(20, 3, 4, 6, None, 3), emit, fake, None
        )
        assert (status, reason) == ("budget_exhausted", "tool_calls")
        return steps

    assert asyncio.run(proposed("unseen-name")) == asyncio.run(
        proposed("renamed-control")
    )


def test_weierstrass_search_preserves_both_free_invariants():
    async def run():
        spec = request(
            equation={
                "kind": "ode",
                "expression": "y3-12*y*y1",
                "dependent": "y",
                "independent": ["x"],
            }
        )
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(30, 15, 4, 10, None, 3), state, worker)
        await tools.analyze()
        result = await tools.dispatch(
            "solve_with_ansatz",
            json.dumps(
                {
                    "auxiliary": "weierstrass",
                    "degree": 2,
                    "coefficients": {p: {"mode": "free"} for p in ("g2", "g3")},
                }
            ),
        )
        assert result["status"] == "verified"
        for candidate in state.solutions.values():
            profile = decode(candidate["profile"]["ast"])
            if profile.func is WeierstrassP:
                _, g2, g3 = profile.args
                assert g2.is_Symbol and g3.is_Symbol and g2 != g3
                assert decode(candidate["verification"]["residual"]["ast"]) == 0
                break
        else:
            raise AssertionError("General Weierstrass family was not verified")

    asyncio.run(run())


@pytest.mark.parametrize(("constant", "function"), [(1, sp.tan), (0, None)])
def test_riccati_real_regimes_reach_original_equation_verification(constant, function):
    async def run():
        spec = request(
            equation={
                "kind": "ode",
                "expression": f"y1-y**2-{constant}",
                "dependent": "y",
                "independent": ["x"],
            }
        )
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(10, 3, 4, 10, None, 2), state, worker)
        await tools.analyze()
        result = await tools.dispatch(
            "solve_with_ansatz",
            json.dumps(
                {
                    "auxiliary": "riccati",
                    "degree": 1,
                    "coefficients": {
                        name: {"mode": "fixed", "value": value}
                        for name, value in {"a": 1, "b": 0, "c": constant}.items()
                    },
                }
            ),
        )
        assert result["status"] == "verified"
        for candidate in state.solutions.values():
            solution = decode(candidate["profile"]["ast"])
            x = next(symbol for symbol in solution.free_symbols if symbol.name == "x")
            assert sp.trigsimp(solution.diff(x) - solution**2 - constant) == 0
            assert candidate["coordinate_exclusions"]
            assert (
                solution.has(function) if function else solution.is_rational_function(x)
            )

    asyncio.run(run())


def test_prepared_coefficients_are_reused_and_rational_result_is_verified():
    async def run():
        state = ResearchState(discard)
        tools = ToolExecutor(request(), Limits(30, 5, 4, 8, None, 3), state, worker)
        await tools.analyze()
        trial = {
            "auxiliary": "weierstrass",
            "degree": 2,
            "coefficients": {
                key: {"mode": "fixed", "value": 0} for key in ("g2", "g3")
            },
        }
        preview = await tools.dispatch(
            "solve_with_ansatz", json.dumps({**trial, "operation": "coefficients"})
        )
        assert preview["status"] == "constructed"
        assert not state.solutions
        solved = await tools.dispatch("solve_with_ansatz", json.dumps(trial))
        assert solved["status"] == "verified"
        assert state.metrics["coefficient_cache_hits"] == 1
        candidate = next(iter(state.solutions.values()))
        assert candidate["verification"]["residual"]["text"] == "0"
        assert candidate["coordinate_exclusions"]

    asyncio.run(run())


def test_specialization_limit_and_hyperbolic_domain():
    x, a = sp.symbols("x a", real=True)
    left = a + sp.tanh(x)
    right = sp.tanh(x)
    assert (
        profile_relation(left, right, (), (), (), (), {a: sp.S.Zero})
        == "specialization"
    )
    assert (
        profile_relation(left, right, (), (), (), (), {a: sp.S.Zero}, continuity=True)
        == "limit"
    )
    assert (
        profile_relation(
            left, right, (a > 0,), (), (), (), {a: sp.S.Zero}, continuity=True
        )
        == "unproved"
    )
    assert (
        profile_relation(sp.coth(x), 1 / sp.tanh(x), (), (), (x,), (x,), {})
        == "equivalent"
    )
    assert (
        profile_relation(sp.coth(x), 1 / sp.tanh(x), (), (), (x,), (), {}) == "unproved"
    )


def test_resume_does_not_repeat_completed_hypotheses_and_preserves_unresolved(tmp_path):
    async def run():
        jobs = []
        symbolic = {"text": "a", "latex": "a", "ast": None}

        async def fake(payload, timeout):
            if payload["action"] == "analyze":
                return await worker(payload, timeout)
            jobs.append(payload["trial"])
            if len(jobs) == 1:
                return {
                    "status": "inconclusive",
                    "coefficient_system": [symbolic],
                    "unresolved_branches": 1,
                    "unresolved_systems": [
                        {
                            "reason": "symbolic branch pending",
                            "equations": [symbolic],
                            "unknowns": [],
                            "conditions": [],
                            "relations": [],
                        }
                    ],
                }
            return {"status": "inconsistent", "coefficient_system": []}

        settings = Settings(
            _env_file=None,
            data_dir=tmp_path,
            reports_dir=tmp_path / "reports",
            max_tool_calls=1,
            max_run_seconds=10,
        )
        async with running_manager(settings, math=fake) as manager:
            first = await manager.wait(
                (await manager.submit(request("baseline")))["id"]
            )
            assert first["status"] == "budget_exhausted"
            second = await manager.wait((await manager.resume(first["id"]))["id"])
            assert second["status"] == "budget_exhausted"
            assert second["research"]["resumed_from"] == first["id"]
            assert (
                second["research"]["hypotheses"][0]
                == first["research"]["hypotheses"][0]
            )
            assert len(jobs) == 2 and jobs[0] != jobs[1]
            second = await manager.report_document(second)
            assert second["research"]["metrics"]["unresolved_branches"] == 1

    asyncio.run(run())


def test_resume_retries_interrupted_hypothesis_before_new_trials():
    async def run():
        attempted = []

        async def math(payload, timeout):
            if payload["action"] == "analyze":
                return await worker(payload, timeout)
            attempted.append(payload["trial"])
            return {"status": "timeout"}

        spec = request(expand_auxiliary_search=True)
        limits = Limits(10, 3, 4, 1, None, 2)
        state = ResearchState(discard)
        tools = ToolExecutor(spec, limits, state, math)
        await tools.analyze()
        trial = SolveArgs(auxiliary="weierstrass", degree=2)
        await tools.dispatch("solve_with_ansatz", trial.model_dump_json())
        interrupted = next(iter(state.hypotheses.values()))
        interrupted.update(status="interrupted", branch_status="interrupted")

        restored = ResearchState(discard)
        restored.restore({**state.snapshot(), "resumed_from": "previous"})
        continuation = ToolExecutor(spec, limits, restored, math)
        continuation.prepare_plan()
        with pytest.raises(BudgetExhausted, match="tool_calls"):
            await complete_hypothesis_coverage(continuation)
        assert restored.hypotheses[interrupted["id"]]["status"] == "interrupted"
        assert attempted[-1] == {**attempted[0], "elimination": "reverse"}
        assert len(attempted) == 2

    asyncio.run(run())


def test_cas_budget_is_used_even_by_agent_coverage():
    async def run():
        calls = []
        events = []

        async def emit(*event):
            events.append(event)

        async def limited(payload, timeout):
            calls.append(timeout)
            if payload["action"] == "analyze":
                return await worker(payload, timeout)
            await asyncio.sleep(timeout)
            return {"status": "timeout"}

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("finish", "finish_research", "{}"),)
                )
            ]
        )
        spec = request("agent")
        result = await conduct(
            spec, Limits(3, 2, 4, 10, None, 2, 0.2), emit, limited, provider
        )
        assert result == ("budget_exhausted", "cas_time")
        assert all(0 < seconds <= 0.2 for seconds in calls)
        assert not events[-1][2]["solutions"]

    asyncio.run(run())


def test_removable_auxiliary_zero_is_not_a_pole_of_the_solution():
    result = execute(
        {
            "action": "solve",
            "equation": request(
                equation={
                    "kind": "ode",
                    "expression": "y1+y**2-1",
                    "dependent": "y",
                    "independent": ["x"],
                }
            ).equation.model_dump(),
            "auxiliary": "riccati",
            "degree": 1,
            "family": "mixed",
            "extend_domain": True,
        }
    )
    smooth = [
        item
        for item in result["candidates"]
        if item["verification"].get("domain_extension")
        and item["profile"].has(sp.tanh)
        and not item["coordinate_exclusions"]
    ]
    assert smooth
    profile = smooth[0]["profile"]
    x = sp.Symbol("x", real=True)
    assert sp.simplify(profile.diff(x) + profile**2 - 1) == 0
    assert profile.subs(x, smooth[0]["shift"]).is_finite
    assert any(
        item["profile"].has(sp.coth)
        and item["coordinate_exclusions"]
        and item["verification"]["status"] == "verified"
        for item in result["candidates"]
    )


@pytest.mark.parametrize("with_trace", [False, True])
def test_resume_only_the_saved_symbolic_branch(with_trace):
    a0, a1 = (sp.Dummy(name, real=True) for name in ("a0", "a1"))
    packet = math_json(
        sp.Tuple(
            sp.Tuple(
                sp.Tuple(a0, a1 - 1),
                sp.Tuple(a0, a1),
                sp.Tuple(sp.Ne(a1, 0)),
                sp.Tuple(),
            )
        )
    )["ast"]
    if with_trace:
        packet = ToolExecutor._unresolved_packet(
            math_json(
                [
                    {
                        "equations": (a0, a1 - 1),
                        "unknowns": (a0, a1),
                        "conditions": (sp.Ne(a1, 0),),
                        "relations": (),
                        "elimination_steps": [
                            {
                                "kind": "factor",
                                "equation": a0 * (a1 - 1),
                                "relations": (sp.Eq(a0, 0),),
                            }
                        ],
                    }
                ]
            )
        )
    result = execute(
        {
            "action": "solve",
            "equation": request(
                equation={
                    "kind": "ode",
                    "expression": "y1+y**2-1",
                    "dependent": "y",
                    "independent": ["x"],
                }
            ).equation.model_dump(),
            "auxiliary": "riccati",
            "degree": 1,
            "unresolved_systems": [packet],
        }
    )
    assert result["resumed_algebraic_branches"] == 1
    assert result["status"] == "verified"
    assert all(item["verification"]["residual"] == 0 for item in result["candidates"])
    if with_trace:
        assert all(
            item["elimination_steps"][0]["kind"] == "factor"
            for item in result["candidates"]
        )


def test_held_out_nonlinear_pde_recovers_exact_stationary_wave():
    equation = {
        "kind": "pde",
        "name": "held-out nonlinear dispersive transport",
        "expression": "ut+uxxx+(2-6*u**2)*ux-(3/5)*(uxx+2*u-2*u**3)",
        "dependent": "u",
        "independent": ["x", "t"],
        "traveling_wave": {"k": 1, "omega": 0},
    }
    result = execute(
        {
            "action": "solve",
            "equation": equation,
            "auxiliary": "riccati",
            "degree": 1,
        }
    )
    s = sp.Symbol("s", real=True)
    assert any(
        sp.simplify(
            item["phase_profile"].xreplace({item["phase_symbol"]: s}) - sp.tanh(s)
        )
        == 0
        and item["verification"]["status"] == "verified"
        and item["verification"]["residual"] == 0
        for item in result["candidates"]
    )


def test_agent_deadline_marks_inflight_coverage_as_timed_out():
    async def run():
        events = []

        async def emit(*event):
            events.append(event)

        async def slow(payload, _timeout):
            if payload["action"] == "analyze":
                return {"status": "analyzed", "pole_orders": [1]}
            await asyncio.sleep(2)
            raise AssertionError("the CAS deadline was not enforced")

        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(ToolCall("finish", "finish_research", "{}"),)
                )
            ]
        )
        result = await conduct(
            request("agent"),
            Limits(0.3, 3, 5, 8, None, 2),
            emit,
            slow,
            provider,
        )
        assert result == ("budget_exhausted", "wall_time")
        final = events[-1][2]
        assert final["hypotheses"][0]["branch_status"] == "timeout"
        assert final["hypothesis_coverage"]["reason"] == "wall_time"

    asyncio.run(run())


def test_duplicate_affine_riccati_reuses_candidate_ids_and_returns_transport():
    async def run():
        jobs = []

        async def instrumented(payload, timeout):
            if payload["action"] == "solve":
                jobs.append(payload)
            return await worker(payload, timeout)

        spec = request(
            equation={
                "kind": "ode",
                "expression": "y1+y**2-1",
                "dependent": "y",
                "independent": ["x"],
            }
        )
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(10, 3, 4, 10, None, 2), state, instrumented)
        await tools.analyze()
        assert state.metrics["catalog_aliases"] > 0
        assert state.metrics.get("catalog_results_reused", 0) == 0
        logistic = await tools.dispatch(
            "solve_with_ansatz", '{"auxiliary":"logistic","degree":1}'
        )
        assert logistic["status"] == "inconsistent"
        assert state.metrics["catalog_results_reused"] > 0
        assert (
            state.metrics["catalog_equivalents_with_result"]
            >= state.metrics["catalog_results_reused"]
        )
        assert state.metrics["duplicates_prevented"] == 0
        ordinary = {"auxiliary": "riccati", "degree": 1}
        solved = await tools.dispatch("solve_with_ansatz", json.dumps(ordinary))
        alias = await tools.dispatch(
            "solve_with_ansatz",
            json.dumps(
                {
                    **ordinary,
                    "coefficients": {
                        "a": {"mode": "fixed", "value": -1},
                        "b": {"mode": "fixed", "value": 2},
                        "c": {"mode": "fixed", "value": 0},
                    },
                }
            ),
        )
        assert len(jobs) == 2
        assert solved["status"] == alias["reused_status"] == "verified"
        assert alias["candidates"] == solved["candidates"]
        transform = alias["parameter_transport"]
        assert transform["phase_scale_squared"] == "1"
        assert transform["source_b"] == "0" and transform["target_b"] == "2"
        q = sp.Symbol("Q", real=True)
        a, b, target_a, target_b = (
            sp.Rational(transform[key])
            for key in ("source_a", "source_b", "target_a", "target_b")
        )
        mapped = (a * q + (b - target_b) / 2) / target_a
        assert sp.expand(mapped.diff(q) * (1 - q**2) - (2 * mapped - mapped**2)) == 0
        assert state.metrics["duplicates_prevented"] == 1

    asyncio.run(run())


def test_omitted_auxiliary_invariant_stays_available_after_request_persistence(
    tmp_path,
):
    async def run():
        spec = request(auxiliary_parameters={"weierstrass": {"g2": 4}})
        settings = Settings(
            _env_file=None,
            data_dir=tmp_path,
            reports_dir=tmp_path / "reports",
            max_tool_calls=1,
            max_run_seconds=8,
        )
        async with running_manager(settings, math=worker) as manager:
            queued = await manager.submit(spec)
            stored = ResearchRequest.model_validate(queued["input"])
            assert stored.auxiliary_parameters.scalars()["weierstrass"] == {
                "g2": "4",
                "g3": "0",
            }
            executor = ToolExecutor(
                stored, Limits(8, 4, 2, 4, None, 2), ResearchState(discard), worker
            )
            await executor.analyze()
            assert any(
                trial.auxiliary == "weierstrass" and set(trial.coefficients) == {"g3"}
                for trial in executor.admissible_trials()
            )

    asyncio.run(run())


def test_affine_alias_prepares_the_same_coefficient_system_as_its_representative():
    async def run():
        spec = request(
            equation={
                "kind": "ode",
                "expression": "y1+y**2-1",
                "dependent": "y",
                "independent": ["x"],
            }
        )
        state = ResearchState(discard)
        tools = ToolExecutor(spec, Limits(10, 3, 4, 10, None, 2), state, worker)
        await tools.analyze()
        alias = {
            "auxiliary": "riccati",
            "degree": 1,
            "operation": "coefficients",
            "coefficients": {
                "b": {"mode": "fixed", "value": 2},
                "c": {"mode": "fixed", "value": 0},
            },
        }
        prepared = await tools.dispatch("solve_with_ansatz", json.dumps(alias))
        assert prepared["status"] == "constructed"
        assert prepared["parameter_transport"]["target_b"] == "2"
        result = await tools.dispatch(
            "solve_with_ansatz", '{"auxiliary":"riccati","degree":1}'
        )
        assert result["status"] == "verified"
        assert state.metrics["coefficient_cache_hits"] == 1

    asyncio.run(run())
