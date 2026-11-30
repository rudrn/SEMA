"""Published profiles are test oracles. Tool payloads contain only the equation and search scope."""

import asyncio
import json
from pathlib import Path

import pytest
import sympy as sp

from sema.agent.state import ResearchState
from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.application.worker import execute
from sema.config import Limits
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.simplest_equations import Q, V, configure
from sema.mathematics.simplest_equations.elliptic import (
    JacobiNormal,
    JacobiSN,
    WeierstrassP,
)
from sema.tools.executor import ToolExecutor


def ode(expression, dependent="y", independent="z", **extra):
    return {
        "kind": "ode",
        "expression": expression,
        "dependent": dependent,
        "independent": [independent],
        **extra,
    }


def benchmark(section):
    directory = Path(__file__).resolve().parents[2] / "benchmarks"
    path = directory / f"kudryashov_2005_section_{section}.json"
    return ResearchRequest.model_validate_json(path.read_bytes()).equation.model_dump()


def trial(
    equation, auxiliary, degree, *, coefficients=None, family="polynomial", **options
):
    result = execute(
        {
            "action": "solve",
            "equation": equation,
            "auxiliary": auxiliary,
            "degree": degree,
            "family": family,
            "trial": {
                "auxiliary": auxiliary,
                "degree": degree,
                "coefficients": coefficients or {},
                **options,
            },
        }
    )
    return result


def fixed(**coefficients):
    return {k: {"mode": "fixed", "value": v} for k, v in coefficients.items()}


def verified(result):
    assert result["status"] == "verified"
    return [
        item
        for item in result["candidates"]
        if item["verification"]["status"] == "verified"
    ]


def test_2005_section_4_discovers_both_quartic_coefficients_and_published_profile():
    # Equations (4.1), (4.8), (4.10), (4.11) with alpha=beta=C0=a=b=0 and gamma=1.
    result = trial(
        benchmark(4),
        "quartic",
        3,
        coefficients={**fixed(c0=0, c2=0, c3=0, c4=1), "c1": {"mode": "solve"}},
    )
    candidates = verified(result)
    assert {
        relation.rhs
        for item in candidates
        for relation in item["auxiliary_parameter_relations"]
    } == {-1, 1}
    expected = 15 + 60 * Q**3 - 60 * Q * V
    matches = [
        item
        for item in candidates
        if sp.cancel(item["polynomial"] - expected) == 0
        and item["verification"]["auxiliary_relation"].rhs == Q**4 + Q
    ]
    assert matches
    assert any(item["implicit_auxiliary"] for item in matches)
    assert any(item["profile"].has(WeierstrassP, JacobiSN) for item in matches)
    (law,) = configure(
        "quartic", {"c1": sp.S.One, "c0": sp.S.Zero, "c2": sp.S.Zero, "c4": sp.S.One}
    )
    third = expected
    for _ in range(3):
        third = law.derivative(third)
    assert law.normal_form(third + expected**2 / 2 - sp.Rational(135, 2)) == 0


@pytest.mark.parametrize(
    ("equation", "form"),
    [
        (benchmark(6), "mixed"),
        (
            ode(
                "-s*(2989/29282+1/2+5/11+16*f/11+f*f1+f**2/2+f1+6*f2/11+f3)",
                "f",
                "phase",
                parameters=["s"],
                assumptions=["s>0"],
                name="renamed",
            ),
            "custom",
        ),
    ],
)
def test_2005_section_6_requires_a_genuinely_mixed_basis(equation, form):
    # Equations (6.14), (6.16), (6.17) with gamma=epsilon=alpha=1 and a=c=d=0.
    custom = [
        {},
        {"q": 1},
        {"q": 2},
        {"velocity": 1},
        {"log_derivative": 1},
    ]
    candidates = verified(
        trial(
            equation,
            "quartic",
            2,
            coefficients=fixed(c0=0, c1=0, c3=0, c4=1) | {"c2": {"mode": "solve"}},
            family="mixed",
            **({"basis": custom} if form == "custom" else {}),
        )
    )
    expected = -sp.Rational(16, 11) - 6 * Q / 11 - 6 * Q**2 + 6 * V + 6 * V / (11 * Q)
    assert any(
        sp.cancel(item["polynomial"] - expected) == 0
        and item["coordinate_exclusions"]
        and item["verification"]["residual"] == 0
        for item in candidates
    )


def test_2012_fisher_and_2022_optical_soliton():
    s = sp.Symbol("s", real=True)
    fisher = verified(trial(ode("y2+5*y1+6*y-6*y**2"), "logistic", 2))
    assert any(sp.cancel(item["polynomial"] - Q**2) == 0 for item in fisher)

    # Optik (20), (22), (30), on the real scalar envelope with A=1 and B=2.
    solitons = verified(
        trial(
            ode("y2-y+2*y**3"),
            "quartic",
            1,
            coefficients=fixed(c0=0, c1=0, c3=0, c4=-1) | {"c2": {"mode": "solve"}},
        )
    )
    for sign in (-1, 1):
        profiles = [
            item["phase_profile"].xreplace({item["phase_symbol"]: s})
            for item in solitons
        ]
        assert any(
            sp.simplify(profile - sign / sp.cosh(s)) == 0 for profile in profiles
        )
        profile = sign / sp.cosh(s)
        assert sp.simplify(profile.diff(s, 2) - profile + 2 * profile**3) == 0


def test_weierstrass_jacobi_and_degeneracy_from_general_cubic():
    candidates = verified(
        trial(
            ode("y2-6*y**2+2"),
            "cubic",
            2,
            coefficients=fixed(c0=0, c2=0, c3=4) | {"c1": {"mode": "solve"}},
        )
    )
    assert any(item["profile"].has(WeierstrassP) for item in candidates)
    assert any(item["profile"].has(JacobiSN) for item in candidates)
    assert all(
        {"periodic", "singular"} <= set(item["classification"])
        for item in candidates
        if item["profile"].has(WeierstrassP)
    )
    degenerations = verified(
        trial(
            ode("y2-6*y**2"),
            "cubic",
            2,
            coefficients=fixed(c0=0, c1=0, c2=0, c3=4),
        )
    )
    s = sp.Symbol("s", real=True)
    assert any(
        sp.cancel(item["phase_profile"].xreplace({item["phase_symbol"]: s}) - 1 / s**2)
        == 0
        for item in degenerations
    )


@pytest.mark.parametrize(
    ("form", "expression"),
    [("cn", "y2+y**3"), ("dn", "y2-3*y/2+2*y**3")],
)
def test_jacobi_normal_forms(form, expression):
    config = ResearchRequest.model_validate(
        {
            "equation": ode(expression),
            "auxiliary_equations": ["jacobi"],
            "auxiliary_parameters": {"jacobi": {"form": form}},
        }
    )
    result = execute(
        {
            "action": "solve",
            "equation": config.equation.model_dump(),
            "degree": 1,
            "auxiliary": "jacobi",
            "auxiliary_parameters": config.auxiliary_parameters.scalars()["jacobi"],
        }
    )
    for item in verified(result):
        assert item["verification"]["residual"] == 0
    assert any(item["profile"].has(JacobiNormal) for item in result["candidates"])
    assert any(
        item["profile"].has(JacobiNormal)
        for item in verified(
            trial(config.equation.model_dump(), "jacobi", 1, jacobi_form=form)
        )
    )


def test_fixed_weierstrass_laurent_profile_keeps_its_domain():
    candidates = verified(
        trial(
            ode("y2-2+6*y**2+2*y**3"),
            "weierstrass",
            1,
            family="laurent",
            coefficients=fixed(g2=4, g3=1),
        )
    )
    candidate = next(item for item in candidates if item["profile"].has(WeierstrassP))
    (function,) = candidate["profile"].atoms(WeierstrassP)
    assert candidate["polynomial"] == 1 / Q
    assert function.args[1:] == (4, 1)
    assert function in candidate["coordinate_exclusions"]
    assert candidate["verification"]["residual"] == 0


def test_verification_cutoff_retains_algebraic_branches():
    result = execute(
        {
            "action": "solve",
            "equation": ode("y1-1+y**2"),
            "auxiliary": "riccati",
            "degree": 1,
            "verification_seconds": 0,
        }
    )
    assert result["status"] == "inconclusive"
    assert result["coefficient_system"]
    assert any(branch["relations"] for branch in result["unresolved_systems"])


def test_fractional_pole_search_verifies_original_ode_with_local_positive_root():
    result = trial(
        ode("y2 - 2*y**3 - 3*y**5"),
        "quartic",
        1,
        root_degree=2,
        basis=[{"q": 1}],
        coefficients=fixed(c0=0, c1=0, c2=0, c3=4, c4=4),
    )
    candidates = verified(result)
    for item in candidates:
        assert item["implicit_auxiliary"]["positive_branch"]
        assert item["verification"]["residual"] == 0
    assert {item["polynomial"] for item in candidates} == {Q, -Q}


def test_agent_builds_custom_system_and_solves_for_auxiliary_parameter():
    async def scenario():
        events = []

        async def emit(kind, payload, snapshot):
            events.append((kind, snapshot))

        request = ResearchRequest.model_validate(
            {
                "mode": "agent",
                "equation": ode("y2-6*y**2+2"),
                "auxiliary_equations": ["cubic"],
                "target_solution_types": ["nonconstant"],
            }
        )
        proposal = {
            "auxiliary": "cubic",
            "degree": 2,
            "basis": [{}, {"q": 1}],
            "coefficients": {"c0": {"mode": "free"}, "c1": {"mode": "solve"}},
        }
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall(
                            "inspect",
                            "solve_with_ansatz",
                            json.dumps(proposal | {"operation": "inspect"}),
                        ),
                        ToolCall(
                            "construct",
                            "solve_with_ansatz",
                            json.dumps(proposal | {"operation": "coefficients"}),
                        ),
                        ToolCall("solve", "solve_with_ansatz", json.dumps(proposal)),
                        ToolCall("finish", "finish_research", "{}"),
                    )
                )
            ]
        )
        await conduct(
            request, Limits(20, 4, 6, 10, None, 2), emit, MathProcess(), provider
        )
        state = events[-1][1]
        derived = next(item for item in state["hypotheses"] if item.get("coefficients"))
        assert derived["status"] == "verified"
        assert state["solutions"]

        expanded = ResearchRequest.model_validate(
            {
                "mode": "agent",
                "equation": ode("y2-2*y**3-3*y**5"),
            }
        )
        executor = ToolExecutor(
            expanded, Limits(20, 4, 6, 10, None, 2), ResearchState(emit), MathProcess()
        )
        await executor.analyze()
        pending = executor.pending_trials()
        assert any(
            item["status"] == "pending" and item.get("root_degree") == 2
            for item in pending
        )
        assert any(item.get("coefficients") for item in pending)

    asyncio.run(scenario())


def test_expanded_agent_reports_skipped_hypotheses_and_renders_root_proof(tmp_path):
    from sema.bootstrap import running_manager
    from sema.config import Settings

    async def scenario():
        request = ResearchRequest.model_validate(
            {
                "mode": "agent",
                "equation": ode("y2-2*y**3-3*y**5"),
                "report_verbosity": "detailed",
                "target_solution_types": ["nonconstant"],
                "search_budget": {"max_degree": 1, "tool_calls": 2, "tool_seconds": 4},
            }
        )
        proposal = {
            "auxiliary": "quartic",
            "degree": 1,
            "root_degree": 2,
            "basis": [{"q": 1}],
            "coefficients": fixed(c0=0, c1=0, c2=0, c3=4, c4=4),
        }
        provider = FakeProvider(
            [
                StructuredResponse(
                    tool_calls=(
                        ToolCall("solve", "solve_with_ansatz", json.dumps(proposal)),
                        ToolCall("finish", "finish_research", "{}"),
                    )
                )
            ]
        )
        settings = Settings(
            _env_file=None,
            database_url="sqlite://",
            data_dir=tmp_path,
            reports_dir=tmp_path / "reports",
        )
        async with running_manager(settings, provider=provider) as manager:
            queued = await manager.submit(request)
            row = await manager.wait(queued["id"])
            report = await manager.report_document(row)
            assert report["status"] == "budget_exhausted"
            assert any(
                trial["status"] == "skipped" for trial in report["skipped_hypotheses"]
            )
            assert report["research"]["solutions"]
            assert report["search_coverage"]["trials"][0]["root_degree"] == 2
            assert all(
                profile["verification"]["residual"]["text"] == "0"
                for profile in report["research"]["solutions"]
            )
            pdf = await manager.published_report(report, "pdf")
            assert pdf is not None and pdf.read_bytes().startswith(b"%PDF")
            typst = await manager.published_report(report, "typ")
            assert typst is not None
            assert (
                "Restrict this interval to the connected component" in typst.read_text()
            )

    asyncio.run(scenario())


def test_exact_comparison_of_different_hyperbolic_formulas():
    from sema.utils.serialization import encode

    z, k, a = sp.symbols("z k a", real=True)
    left = a - 12 * k**2 * ((1 - sp.tanh(z) ** 2) / sp.tanh(z)) ** 2
    right = a - 48 * k**2 * (sp.coth(2 * z) ** 2 - 1)
    assert (
        execute(
            {
                "action": "compare",
                "left": encode(left),
                "right": encode(right),
                "conditions": [encode(sp.Ne(z, 0))],
            }
        )["status"]
        == "equivalent"
    )


@pytest.mark.parametrize("mode", ["free", "solve"])
def test_weierstrass_keeps_both_invariants_for_a_third_order_equation(mode):
    from sema.mathematics.simplest_equations.elliptic import WeierstrassPPrime

    equation = ode("y3-12*y*y1")
    solutions = verified(
        trial(
            equation,
            "weierstrass",
            2,
            coefficients={key: {"mode": mode} for key in ("g2", "g3")},
        )
    )
    candidate = next(item for item in solutions if item["profile"].func is WeierstrassP)
    profile = candidate["profile"]
    _, g2, g3 = profile.args
    assert g2.is_Symbol and g3.is_Symbol and g2 != g3
    assert not candidate["auxiliary_parameter_relations"]
    assert (
        sp.Ne(g2**3 - 27 * g3**2, 0).canonical
        in candidate["verification"]["conditions"]
    )
    phase = sp.Symbol("z", real=True)
    assert profile.diff(phase) == WeierstrassPPrime(*profile.args)
    assert sp.expand(profile.diff(phase, 3) - 12 * profile * profile.diff(phase)) == 0


@pytest.mark.parametrize(
    ("a", "b", "c", "expected_count", "functions"),
    [
        (-1, 0, 1, 2, (sp.tanh, sp.coth)),
        (-1, 0, -1, 1, (sp.tan,)),
        (-1, 2, -1, 1, ()),
        (0, 2, -1, 2, (sp.exp,)),
        (0, 0, 1, 1, ()),
        (0, 0, 0, 0, ()),
    ],
)
def test_real_riccati_discriminants_and_degenerate_laws(
    a, b, c, expected_count, functions
):
    from sema.mathematics.simplest_equations.riccati import Riccati

    x, shift = sp.symbols("x shift", real=True)
    rhs = a * Q**2 + b * Q + c
    realized = Riccati("riccati", 1, rhs).realizations(x, shift, {})
    assert len(realized) == expected_count
    for function in functions:
        assert any(profile.q.has(function) for profile in realized)
    for profile in realized:
        assert (
            sp.trigsimp(sp.simplify(profile.q.diff(x) - rhs.xreplace({Q: profile.q})))
            == 0
        )
    if c == -1 and a == -1 and b == 0:
        assert realized[0].exclusions == (sp.cos(x - shift),)
    if a == -1 and b == 2:
        assert realized[0].exclusions == (x - shift,)
