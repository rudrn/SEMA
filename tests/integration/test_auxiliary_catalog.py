import asyncio
import json
from pathlib import Path

import pytest
import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.conditions import zero_under
from sema.mathematics.parser import parse_equation
from sema.mathematics.simplest_equations.elliptic import (
    JacobiSN,
    JacobiSNPrime,
    QuarticQ,
    QuarticQPrime,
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


def check_parameterized_pde(spec, solution, profile):
    profile = profile.doit().replace(sp.coth, lambda phase: 1 / sp.tanh(phase))
    equation = parse_equation(
        spec.expression,
        spec.dependent,
        spec.independent,
        spec.parameters,
        spec.assumptions,
        None,
    )
    symbols = {symbol.name: symbol for symbol in profile.atoms(sp.Dummy)}

    def decode_relation(item):
        relation = decode(item["ast"])
        return relation.xreplace(
            {
                symbol: symbols.setdefault(symbol.name, symbol)
                for symbol in relation.atoms(sp.Dummy)
            }
        )

    values = {
        relation.lhs: relation.rhs
        for relation in map(decode_relation, solution["parameter_relations"])
    }
    conditions = tuple(map(decode_relation, solution["verification"]["conditions"]))
    jets = {
        jet: profile.diff(*zip(equation.coordinates, orders, strict=True))
        for jet, orders in equation.jets.items()
    }
    residual = equation.expression.xreplace(jets).subs(values, simultaneous=True)
    if profile.has(sp.cosh):
        assert sp.simplify(residual.rewrite(sp.exp)) == 0
        return
    if profile.has(QuarticQ):
        (function,) = profile.atoms(QuarticQ)
        q, prime = sp.Dummy("q"), sp.Dummy("v")
        values = {}
        for item in residual.atoms(QuarticQ, QuarticQPrime):
            assert sp.expand(item.args[0] - function.args[0]) == 0
            assert item.args[1:7] == function.args[1:7]
            values[item] = q if item.func is QuarticQ else prime
        quartic = sum(
            value * q**power for power, value in enumerate(function.args[1:6])
        )
        numerator = sp.cancel(residual.xreplace(values)).as_numer_denom()[0]
        coefficients = sp.Poly(
            sp.rem(numerator, prime**2 - quartic, prime), q, prime
        ).coeffs()
    else:
        residual = residual.xreplace(
            {item: sp.tanh(sp.expand(item.args[0])) for item in residual.atoms(sp.tanh)}
        )
        variables = {item: sp.Dummy() for item in residual.atoms(sp.tanh)}
        numerator = sp.cancel(residual.xreplace(variables)).as_numer_denom()[0]
        coefficients = (
            sp.Poly(numerator, *variables.values()).coeffs()
            if variables
            else [numerator]
        )
    for coefficient in coefficients:
        assert zero_under(coefficient, conditions), (coefficient, conditions)


@pytest.mark.parametrize(
    ("case", "function", "count"),
    [
        ("riccati", sp.tan, 1),
        ("jacobi", JacobiSN, 2),
        ("jacobi_quartic", QuarticQ, 4),
        ("weierstrass", WeierstrassP, 2),
        ("log_derivative", None, 1),
        ("kdv_burgers", sp.tanh, 6),
        ("modified_kdv_burgers", sp.cosh, 2),
        ("quadratic_reaction", sp.tanh, 24),
        ("cubic_reaction", sp.tanh, 8),
        ("kuramoto_sivashinsky", sp.tanh, 6),
        ("quadratic_diffusion", sp.tanh, 8),
        ("cubic_diffusion", sp.tanh, 4),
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
        if request.equation.kind == "pde" and request.equation.parameters:
            check_parameterized_pde(request.equation, solution, profile)
        else:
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
            "input": request.model_dump(mode="json"),
            "status": status,
            "reason": reason,
            "research": snapshot,
        }
    )
    assert "The original equation holds identically" in report
    if request.source:
        assert (
            f"equation ({request.source.equation_number}), page {request.source.page}"
            in report
        )
    if case == "modified_kdv_burgers":
        assert len(snapshot["hypotheses"][0]["candidates"]) == 4
        assert sp.simplify(profiles[0] + profiles[1]) == 0
        assert all(
            decode(s["verification"]["direct_residual"]["ast"]) == 0
            for s in snapshot["solutions"]
        )
        assert "separate search hypotheses" in report
        assert "also has formal roots" in report
        assert "Derivation and verification: hypothesis 1, branch" in report
    if case == "cubic_diffusion":
        assert "Specialization imposed before the search." in report.split("## 2.")[0]
        assert request.source.specialization.startswith("The request sets beta = 0")
    if case in ("riccati", "jacobi", "log_derivative"):
        assert "connected open sets satisfying" in report
    if case == "log_derivative":
        assert "powers of $Q'/Q$" in report
    if case == "jacobi_quartic":
        assert "## 5. Verified particular solutions" in report
        assert "initial-value problem" in report
        assert all(solution["implicit_auxiliary"] for solution in snapshot["solutions"])
    if case in ("jacobi", "jacobi_quartic", "weierstrass"):
        assert "Pole weight" in report


def test_agent_restarts_kdv_burgers_search(tmp_path):
    payload = json.loads(Path("benchmarks/kdv_burgers.json").read_bytes())
    request = ResearchRequest.model_validate({**payload, "mode": "agent"})
    search = StructuredResponse(
        tool_calls=(
            ToolCall(
                "solve", "solve_with_ansatz", '{"degree":2,"auxiliary":"riccati"}'
            ),
            ToolCall("finish", "finish_research", "{}"),
        ),
        tokens=50,
    )
    report_response = StructuredResponse(content="", tokens=10)
    provider = FakeProvider([search, report_response, search, report_response])
    settings = Settings(_env_file=None, database_url="sqlite://", reports_dir=tmp_path)

    async def run_twice():
        async with running_manager(settings, provider=provider) as manager:
            documents = []
            for _ in range(2):
                queued = await manager.submit(request)
                assert queued["research"] == {}
                row = await manager.wait(queued["id"])
                documents.append(await manager.report_document(row))
            return documents

    first, second = asyncio.run(run_twice())
    assert first["id"] != second["id"]
    for document in (first, second):
        assert document["status"] == "completed"
        assert document["research"]["solutions"]
        assert any(
            event["kind"] == "hypothesis_finished" for event in document["events"]
        )
    search_calls = [messages for messages, tools, _ in provider.requests if tools]
    assert len(search_calls) == 2
    assert search_calls[0] == search_calls[1]
    summary = json.loads(search_calls[1][1]["content"])
    assert summary["hypotheses"] == summary["verified"] == []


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
    assert events[-1][2]["report_narrative"]["status"] == "unavailable"
    (solution,) = events[-1][2]["solutions"]
    assert check_residual("log_derivative", decode(solution["profile"]["ast"])) == 0
