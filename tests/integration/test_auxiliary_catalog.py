import asyncio
import json
from pathlib import Path

import pytest
import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.config import Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.simplest_equations.elliptic import (
    JacobiSN,
    JacobiSNPrime,
    QuarticQ,
    WeierstrassP,
    WeierstrassPPrime,
)
from sema.reporting.renderer import markdown
from sema.utils.serialization import decode


def check_residual(case, profile):
    z, x, t = sp.symbols("z x t", real=True)
    if case == "riccati":
        return sp.trigsimp(profile.diff(z) - profile**2 - 2 * profile - 3)
    if case == "jacobi":
        residual = sp.cancel(profile.diff(z, 2) - profile**3 + 3 * profile / 2)
        (q,) = profile.atoms(JacobiSN)
        v = JacobiSNPrime(*q.args)
        return sp.rem(
            residual.as_numer_denom()[0], v**2 - (1 - q**2) * (1 - q**2 / 2), v
        )
    if case == "jacobi_quartic":
        return sp.expand(profile.diff(z, 2) - 2 * profile**3)
    if case == "log_derivative":
        return sp.cancel(profile.diff(z) - profile**2)
    residual = profile.diff(t) + 6 * profile * profile.diff(x) + profile.diff(x, 3)
    for q in profile.atoms(JacobiSN):
        v = JacobiSNPrime(*q.args)
        residual = sp.rem(sp.expand(residual), v**2 - (1 - q**2) * (1 - q**2 / 2), v)
    return sp.expand(residual)


@pytest.mark.parametrize(
    ("case", "function", "count"),
    [
        ("riccati", sp.tan, 1),
        ("jacobi", JacobiSN, 2),
        ("jacobi_quartic", QuarticQ, 4),
        ("weierstrass", WeierstrassP, 2),
        ("log_derivative", None, 1),
    ],
)
def test_catalog_case_via_math_process(case, function, count):
    request = ResearchRequest.model_validate_json(
        Path(f"benchmarks/{case}.json").read_bytes()
    )
    snapshot = {}

    async def record(kind, payload, research):
        snapshot.update(research)

    limits = Settings().limits(request.search_budget)
    status, reason = asyncio.run(conduct(request, limits, record, MathProcess(), None))
    assert status == "completed"
    assert len(snapshot["solutions"]) == count
    profiles = []
    for solution in snapshot["solutions"]:
        assert solution["type"] == "nonconstant"
        assert solution["verification"]["status"] == "verified"
        profile = decode(solution["profile"]["ast"])
        assert check_residual(case, profile) == 0
        profiles.append(profile)
    if function:
        assert any(profile.has(function) for profile in profiles)
    if case == "weierstrass":
        assert any(profile.has(JacobiSN) for profile in profiles)
        assert any(
            decode(s["profile"]["ast"]).has(WeierstrassPPrime) is False
            and s["interval"] == "weierstrass"
            for s in snapshot["solutions"]
        )

    report = markdown(
        {
            "id": "test",
            "input": {
                **request.model_dump(mode="json"),
                "report_verbosity": "detailed",
            },
            "status": status,
            "reason": reason,
            "research": snapshot,
        }
    )
    assert "The original equation holds identically" in report
    if case in ("riccati", "jacobi", "log_derivative"):
        assert "connected open sets where" in report
    if case == "log_derivative":
        assert "powers of $Q_{z}/Q$" in report
    if case == "jacobi_quartic":
        assert "## 4. Construction of exact solutions" in report
        assert "initial-value problem" in report
        assert all(solution["implicit_auxiliary"] for solution in snapshot["solutions"])
    if case in ("jacobi", "jacobi_quartic", "weierstrass"):
        assert "Pole weight" in report


@pytest.mark.parametrize(
    "changes",
    [
        {"auxiliary_equations": ["logistic", "logistic"]},
        {"auxiliary_parameters": {"riccati": {"a": 1}}},
        {"ansatz_families": ["log_derivative", "log_derivative"]},
        {
            "auxiliary_equations": ["jacobi"],
            "auxiliary_parameters": {"jacobi": {"m": 1, "quartic": [1, 2, 3, 4, 5]}},
        },
        {
            "auxiliary_equations": ["riccati"],
            "auxiliary_parameters": {"riccati": {"a": "z"}},
        },
        {
            "auxiliary_equations": ["riccati"],
            "auxiliary_parameters": {"riccati": {"a": "f(1)"}},
        },
    ],
)
def test_catalog_parameters_use_the_restricted_grammar(changes):
    with pytest.raises(ValidationError):
        ResearchRequest.model_validate(
            {
                "equation": {
                    "kind": "ode",
                    "expression": "y1",
                    "dependent": "y",
                    "independent": ["z"],
                },
                **changes,
            }
        )


def test_agent_can_use_configured_auxiliary_family_only():
    case = json.loads(Path("benchmarks/log_derivative.json").read_bytes())
    request = ResearchRequest.model_validate({**case, "mode": "agent"})
    provider = FakeProvider(
        [
            StructuredResponse(
                tool_calls=(
                    ToolCall("catalog", "list_simplest_equations", "{}"),
                    ToolCall("excluded", "solve_with_ansatz", '{"degree":1}'),
                    ToolCall(
                        "disabled",
                        "solve_with_ansatz",
                        '{"degree":1,"auxiliary":"weierstrass"}',
                    ),
                    ToolCall(
                        "rational",
                        "solve_with_ansatz",
                        '{"degree":1,"auxiliary":"weierstrass","family":"log_derivative"}',
                    ),
                ),
                tokens=60,
            ),
            StructuredResponse(
                tool_calls=(ToolCall("finish", "finish_research", "{}"),), tokens=20
            ),
        ]
    )
    events = []

    async def record(kind, payload, research):
        events.append((kind, payload, research))

    status, _ = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            record,
            MathProcess(),
            provider,
        )
    )
    assert status == "completed"
    assert [payload["code"] for kind, payload, _ in events if kind == "tool_error"] == [
        "auxiliary_excluded",
        "ansatz_family_excluded",
    ]
    catalog = next(
        message
        for message in provider.requests[1][0]
        if message.get("tool_call_id") == "catalog"
    )
    assert json.loads(catalog["content"])["equations"][0]["id"] == "weierstrass"
    first_messages, _, _ = provider.requests[0]
    guide = first_messages[0]["content"]
    assert "V^2 = 4Q^3 - g2 Q - g3" in guide
    assert "requires Q != 0" in guide
    assert "logistic:" not in guide
    assert "Weights for polynomial terms" not in guide
    assert "report_narrative" not in events[-1][2]
    (solution,) = events[-1][2]["solutions"]
    assert check_residual("log_derivative", decode(solution["profile"]["ast"])) == 0
