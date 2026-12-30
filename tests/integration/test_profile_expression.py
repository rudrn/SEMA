"""Model-proposed profile trees are data, evaluated by the same bounded worker."""

import asyncio
import json

import pytest
import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.application.trial import SolveArgs
from sema.application.worker import execute
from sema.config import Limits
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.simplest_equations import Q, V
from sema.tools.executor import ToolExecutor

EQUATION = dict(kind="ode", dependent="y", independent=["z"], expression="y1+2*y-y**2")
D = {"operation": "derivative", "argument": "Q"}
RATIO = {
    "operation": "divide",
    "numerator": D,
    "denominator": {"operation": "add", "arguments": ["Q", "b0"]},
}


def calculate(tree, *, degree=1, law="riccati", operation="solve", equation=EQUATION):
    trial = SolveArgs(
        auxiliary=law, degree=degree, expression=tree, operation=operation
    )
    return execute(
        dict(
            action="solve",
            equation=equation,
            degree=degree,
            auxiliary=law,
            trial=trial.model_dump(),
        )
    )


def test_shifted_log_derivative_original_residual():
    r = calculate(RATIO)
    assert r["status"] == "verified"
    assert [s.name for s in r["unknowns"]] == ["b0"]
    assert len(r["candidates"]) == 2
    for s in r["candidates"]:
        y = s["profile"]
        assert s["verification"]["status"] == "verified"
        assert (
            sp.cancel(
                (y.diff(sp.Symbol("z", real=True)) + 2 * y - y**2).rewrite(sp.exp)
            )
            == 0
        )
        assert s["coordinate_exclusions"]


def test_nested_elliptic_derivatives_and_shared_amplitudes():
    # d/dz (a0 Q^2) + a0 Q Q' = 3 a0 Q V
    tree = dict(
        operation="add",
        arguments=[
            dict(
                operation="derivative",
                argument=dict(
                    operation="multiply",
                    arguments=["a0", dict(operation="power", argument="Q", exponent=2)],
                ),
            ),
            dict(operation="multiply", arguments=["a0", "Q", D]),
        ],
    )
    result = calculate(tree, law="quartic", degree=3, operation="coefficients")
    (a,) = result["unknowns"]
    assert sp.expand(result["ansatz"] - 3 * a * Q * V) == 0
    assert calculate(tree, law="quartic", degree=2)["status"] == "unsupported"


def test_cancelled_divisors_and_zero_pivots():
    eq = {**EQUATION, "expression": "y1+y**2-1"}
    for factor in ("Q", "a0"):
        tree = dict(
            operation="divide",
            numerator=dict(operation="multiply", arguments=["Q", factor]),
            denominator=factor,
        )
        result = calculate(tree, equation=eq)
        assert result["status"] == "verified"
        s = result["candidates"][0]
        if factor == "Q":
            assert s["profile"] in s["coordinate_exclusions"]
        else:
            assert sp.Ne(result["unknowns"][0], 0) in s["verification"]["conditions"]
    assert (
        calculate(dict(operation="divide", numerator="Q", denominator=0))["status"]
        == "unsupported"
    )
    assert (
        calculate(
            dict(operation="divide", numerator="Q", denominator=D), law="quartic"
        )["status"]
        == "unsupported"
    )


@pytest.mark.parametrize(
    "tree",
    [
        "Q**2",
        "k",
        "a8",
        True,
        1.25,
        {"operation": "eval", "argument": "Q"},
        {"operation": "power", "argument": "Q", "exponent": -1},
        {"operation": "add", "arguments": ["Q"]},
        {**D, "unused": 1},
        {
            "operation": "power",
            "argument": {"operation": "power", "argument": D, "exponent": 8},
            "exponent": 8,
        },
    ],
)
def test_strict_tree(tree):
    with pytest.raises(ValidationError):
        SolveArgs(degree=1, expression=tree)


def test_discovery_uses_compiled_expression():
    async def run():
        events = []

        async def emit(kind, payload, state):
            events.append((kind, state))

        req = ResearchRequest.model_validate(
            dict(
                mode="discovery",
                equation=EQUATION,
                target_solution_types=["nonconstant"],
            )
        )
        args = dict(degree=1, auxiliary="riccati", expression=RATIO)
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall("trial", "solve_with_ansatz", json.dumps(args)),
                    )
                )
            ]
        )
        assert ToolExecutor.trial_key(SolveArgs(**args)) != ToolExecutor.trial_key(
            SolveArgs(degree=1, auxiliary="riccati")
        )
        await conduct(
            req, Limits(30, 5, 1, 3, 256000, 3), emit, MathProcess(), provider
        )
        messages, schemas, _ = provider.requests[0]
        assert "Nested rational profiles" in messages[0]["content"]
        assert "expression" in schemas[0]["function"]["parameters"]["properties"]
        h = events[-1][1]["hypotheses"][-1]
        assert h["selector"] == "discovery"
        assert h["trial"]["expression"] == RATIO
        assert h["branch_status"] == "verified"

    asyncio.run(run())


def test_expression_report_and_stage_snapshot(tmp_path):
    from sema.bootstrap import running_manager
    from sema.config import Settings

    async def run():
        proposal = SolveArgs(degree=1, auxiliary="riccati", expression=RATIO)
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall(
                            "test",
                            "solve_with_ansatz",
                            proposal.model_dump_json(exclude_defaults=True),
                        ),
                    )
                )
            ]
        )
        request = ResearchRequest.model_validate(
            dict(
                mode="heuristic_then_agent",
                equation=EQUATION,
                target_solution_types=["nonconstant"],
                expand_auxiliary_search=False,
                auxiliary_equations=["riccati"],
                ansatz_families=["polynomial"],
                search_budget=dict(agent_steps=1, tool_calls=20, max_degree=1),
            )
        )
        settings = Settings(
            _env_file=None, data_dir=tmp_path, reports_dir=tmp_path / "reports"
        )
        async with running_manager(settings, provider=provider) as manager:
            run = await manager.wait((await manager.submit(request))["id"])
            report = await manager.report_document(run)
            state = report["research"]
            assert state["metrics"]["heuristic_stage"]["solution_ids"]
            assert state["hypotheses"][-1]["trial"]["expression"] == RATIO
            assert state["hypotheses"][-1]["branch_status"] == "verified"
            md = next(settings.report_archive_dir.glob("*.md")).read_text()
            assert "rational differential expression" in md
            assert "The construction requires" in md
            assert (
                next(settings.report_archive_dir.glob("*.pdf"))
                .read_bytes()
                .startswith(b"%PDF")
            )

    asyncio.run(run())
