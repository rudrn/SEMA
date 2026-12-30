"""Research reports for the seven PDE benchmarks.

Direct execution uses local heuristic search unless a model mode is requested.
Pytest runs the same search and report checks without network access.
"""

import argparse
import asyncio
import json
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

import pytest
import sympy as sp

from sema.application.contracts import ResearchRequest, SearchBudget
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.application.worker import execute
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.llm.base import Provider, StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.conditions import zero_under
from sema.mathematics.parser import parse_equation
from sema.mathematics.simplest_equations.elliptic import QuarticQ, QuarticQPrime
from sema.mathematics.solution_identity import profile_relation
from sema.reporting.files import archive_path, report_path
from sema.reporting.pdf import render_pdf, render_typst
from sema.reporting.renderer import _mathematical_notation, _paper_expression, markdown
from sema.utils.serialization import decode, math_json

CASES = (
    "kdv_burgers",
    "modified_kdv_burgers",
    "quadratic_reaction",
    "cubic_reaction",
    "kuramoto_sivashinsky",
    "quadratic_diffusion",
    "cubic_diffusion",
)
BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def test_ks_cubic_riccati_worker_recovers_all_dispersion_branches():
    spec = request_for("kuramoto_sivashinsky").equation
    result = asyncio.run(
        MathProcess()(
            {
                "action": "solve",
                "equation": spec.model_dump(),
                "auxiliary": "riccati",
                "degree": 3,
                "extend_domain": True,
            },
            6,
        )
    )
    assert result["status"] == "verified"
    assert result["unresolved_branches"] == 0
    recovered = set()
    for candidate in result["candidates"]:
        assert candidate["verification"]["status"] == "verified"
        profile = decode(candidate["profile"]["ast"])
        check_parameterized_pde(spec, candidate, profile)
        relations = {
            entry.lhs.name: entry.rhs
            for entry in (
                decode(node["ast"]) for node in candidate["parameter_relations"]
            )
        }
        recovered.add(
            (sp.simplify(relations["sigma"]), sp.simplify(relations["k"] ** 2))
        )
    assert recovered == {
        (0, sp.Rational(11, 76)),
        *((sign * 4, sp.Rational(1, 4)) for sign in (-1, 1)),
        *((sign * 12 / sp.sqrt(47), sp.Rational(1, 188)) for sign in (-1, 1)),
        *((sign * 16 / sp.sqrt(73), sp.Rational(1, 292)) for sign in (-1, 1)),
    }


def test_scientific_notation_and_long_formula_layout():
    text = r"$$Y_{3} = aux_{g2} Y_{1} + auxc_{0} + q_{init} + Cint$$"
    assert (
        _mathematical_notation(text)
        == "$$y_{zzz} = g_{2} y_{z} + c_{0} + Q_{0} + C_{1}$$"
    )
    terms = " + ".join("x^2" for _ in range(60))
    typst = render_typst(f"$$ {terms} $$".encode())
    check = (
        f"\n#context assert(measure(wrap-math(${terms}$.body, 200pt)).width <= 201pt)"
    )
    assert render_pdf(typst + check.encode()).startswith(b"%PDF-")

    q, constant, linear, quadratic, jet = (
        sp.Dummy(name) for name in ("Q", "a0", "a1", "a2", "y3")
    )
    k = sp.Symbol("k")
    polynomial = math_json(constant + linear * q + quadratic * q**2)
    assert _paper_expression(polynomial, ascending=True, parameters=frozenset()) == (
        r"a_{0} + a_{1} Q + a_{2} Q^{2}"
    )
    product = math_json(3 * k**3 * constant * jet)
    assert _paper_expression(product, parameters=frozenset({"a0"})) == (
        r"3 k^{3} a_{0}^{(y)} y_{zzz}"
    )
    assert _mathematical_notation(r"$z=k x-\omega t$", frozenset()) == (
        r"$z=k x-\omega t$"
    )


def request_for(case: str) -> ResearchRequest:
    payload = json.loads((BENCHMARKS / f"{case}.json").read_bytes())
    return ResearchRequest.model_validate({**payload, "mode": "agent"})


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


def test_agent_restarts_kdv_burgers_search(tmp_path):
    request = request_for("kdv_burgers").model_copy(
        update={
            "expand_auxiliary_search": False,
            "search_budget": SearchBudget(max_degree=2),
        }
    )
    search = StructuredResponse(
        tool_calls=(
            ToolCall(
                "solve", "solve_with_ansatz", '{"degree":2,"auxiliary":"riccati"}'
            ),
            ToolCall("finish", "finish_research", "{}"),
        ),
        tokens=50,
    )
    provider = FakeProvider([search, search])
    settings = Settings(
        _env_file=None,
        database_url="sqlite://",
        data_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        max_run_seconds=0.01,
        max_agent_steps=1,
        max_tool_calls=1,
        max_agent_tokens=1,
        max_ansatz_degree=1,
    )

    async def run_twice():
        async with running_manager(settings, provider=provider) as manager:
            documents = []
            for _ in range(2):
                queued = await manager.submit(request)
                assert queued["research"] == {}
                row = await manager.wait(queued["id"])
                documents.append(await manager.report_document(row))
            first, second = documents
            visible = report_path(settings.reports_dir, second)
            first_pdf = await manager.published_report(first, "pdf")
            second_pdf = await manager.published_report(second, "pdf")
            assert first_pdf is not None and second_pdf is not None
            assert first_pdf.read_bytes() == second_pdf.read_bytes()
            assert visible.read_bytes() == second_pdf.read_bytes()
            assert set(settings.reports_dir.iterdir()) == {
                visible.with_suffix(f".{extension}") for extension in ("pdf", "typ")
            }
            return documents

    first, second = asyncio.run(run_twice())
    assert first["id"] != second["id"]
    for document in (first, second):
        assert document["status"] == "completed"
        assert document["research"]["hypothesis_coverage"] == {
            "planned": 4,
            "attempted": 4,
            "evaluated": 4,
            "reason": None,
        }
        assert document["research"]["solutions"]
        assert "report_narrative" not in document["research"]
        report = archive_path(
            settings.report_archive_dir, document["id"], "md"
        ).read_text()
        assert "## Appendix. Search coverage and limitations" in report
        assert any(
            event["kind"] == "hypothesis_finished" for event in document["events"]
        )
    search_calls = [messages for messages, tools, _ in provider.requests if tools]
    assert len(search_calls) == 2
    assert search_calls[0] == search_calls[1]
    summary = json.loads(search_calls[1][1]["content"])
    assert summary["hypotheses"] == summary["verified"] == []
    short_document = deepcopy(second)
    short_document["input"]["report_verbosity"] = "summary"
    detailed_document = deepcopy(second)
    detailed_document["input"]["report_verbosity"] = "detailed"
    short, detailed = markdown(short_document), markdown(detailed_document)
    assert short == markdown(short_document)
    for text in (short, detailed):
        construction = text.split("## 4. Construction of exact solutions", 1)[1].split(
            "## 5. Summary of obtained solutions", 1
        )[0]
        hypotheses = second["research"]["hypotheses"]
        headings = [
            construction.index(f"### Hypothesis {i}.")
            for i in range(1, len(hypotheses) + 1)
        ]
        assert headings == sorted(headings)
        assert "Computation result" not in construction
        assert r"\begin{aligned}" in construction
        appendix = text.split("## Appendix.", 1)[1]
        assert appendix.count("**Hypothesis ") == len(hypotheses)
        assert "Verification in the original equation" in construction
    assert short_document["research"] == detailed_document["research"]


def check_equation_report(
    settings: Settings, request: ResearchRequest, report: dict
) -> Path:
    assert report["status"] in {"completed", "budget_exhausted"}, report["reason"]
    research = report["research"]
    coverage = research["hypothesis_coverage"]
    assert 2 <= coverage["planned"]
    assert 0 <= coverage["attempted"] <= coverage["planned"]
    if not request.expand_auxiliary_search:
        assert coverage["attempted"] == coverage["planned"]
        assert research["solutions"], request.equation.name
    solutions = research["solutions"]
    for solution in solutions:
        assert solution["type"] == "nonconstant"
        assert solution["verification"]["status"] == "verified"
        assert solution["verification"]["residual"]["text"] == "0"
        if not request.expand_auxiliary_search:
            check_parameterized_pde(
                request.equation, solution, decode(solution["profile"]["ast"])
            )
    if (
        not request.expand_auxiliary_search
        and request.equation.name == "kuramoto-sivashinsky"
    ):
        expected = {
            0: sp.Rational(11, 76),
            4: sp.Rational(1, 4),
            -4: sp.Rational(1, 4),
            12 / sp.sqrt(47): sp.Rational(1, 188),
            -12 / sp.sqrt(47): sp.Rational(1, 188),
            16 / sp.sqrt(73): sp.Rational(1, 292),
            -16 / sp.sqrt(73): sp.Rational(1, 292),
        }
        recovered = set()
        for solution in solutions:
            if not decode(solution["profile"]["ast"]).has(sp.tanh):
                continue
            relations = {
                equality.lhs.name: equality.rhs
                for item in solution["parameter_relations"]
                if (equality := decode(item["ast"])) is not None
            }
            if "sigma" in relations and "k" in relations:
                recovered.add(
                    (sp.simplify(relations["sigma"]), sp.simplify(relations["k"] ** 2))
                )
        assert expected.items() <= recovered

    source = archive_path(settings.report_archive_dir, report["id"], "md").read_text()
    assert request.source is not None
    assert (
        f"equation ({request.source.equation_number}), page {request.source.page}"
        in source
    )
    assert "Omitted elimination steps" not in source
    for number, hypothesis in enumerate(research["hypotheses"], 1):
        assert f"### Hypothesis {number}." in source
        derivations = hypothesis.get("result", {})
        if any(
            "coefficient_system" in part
            for part in derivations.get("components", [derivations])
        ):
            assert "coefficient system" in source
    if request.source.specialization:
        assert "Specialization imposed before the search." in source.split("## 2.")[0]
    if (
        not request.expand_auxiliary_search
        and request.equation.name == "modified-kdv-burgers"
    ):
        assert any(
            item["amplitude"]["ast"]
            for item in research["analysis"]["balances"]
            if item["amplitude"]
        )
        assert any(
            decode(solution["profile"]["ast"]).has(sp.cosh) for solution in solutions
        )
        assert all(
            "degenerate_pde" in solution["classification"]
            and any(
                item["text"] == "mu" for item in solution["parameters"]["specialized"]
            )
            for solution in solutions
        )
    pdf = report_path(settings.reports_dir, report)
    contents = pdf.read_bytes()
    assert contents.startswith(b"%PDF-")
    assert (
        contents
        == archive_path(settings.report_archive_dir, report["id"], "pdf").read_bytes()
    )
    typst = report_path(settings.reports_dir, report, "typ")
    assert (
        typst.read_bytes()
        == archive_path(settings.report_archive_dir, report["id"], "typ").read_bytes()
    )
    return pdf


async def regenerate_reports(
    settings: Settings,
    provider: Provider | None = None,
    *,
    offline: bool = False,
    requests: Iterable[ResearchRequest] | None = None,
) -> list[Path]:
    reports = []
    if requests is None:
        requests = (request_for(case) for case in CASES)
    async with running_manager(settings, provider=provider) as manager:
        for request in requests:
            if offline:
                request = request.model_copy(
                    update={"mode": "heuristic", "adaptive_search": True}
                )
            queued = await manager.submit(request)
            finished = await manager.wait(queued["id"])
            document = await manager.report_document(finished)
            pdf = check_equation_report(settings, request, document)
            reports.append(pdf)
            print(pdf, flush=True)
    return reports


def test_all_equation_reports(tmp_path):
    finish = StructuredResponse(
        tool_calls=(ToolCall("finish", "finish_research", "{}"),)
    )
    provider = FakeProvider([finish] * len(CASES))
    settings = Settings(
        _env_file=None, data_dir=tmp_path, reports_dir=tmp_path / "reports"
    )
    # Freeze the original narrow workload for the independent mathematical regression.
    # The expanded production inputs are exercised separately below.
    weights = (2, 1, 2, 1, 3, 2, 1)
    requests = (
        request_for(case).model_copy(
            update={
                "expand_auxiliary_search": False,
                "search_budget": SearchBudget(max_degree=weight),
            }
        )
        for case, weight in zip(CASES, weights, strict=True)
    )
    paths = asyncio.run(regenerate_reports(settings, provider, requests=requests))
    assert len(set(paths)) == len(CASES)
    reports = {
        report["input"]["equation"]["name"]: report
        for path in settings.report_archive_dir.glob("*.json")
        if (report := json.loads(path.read_bytes()))
    }
    kdv = reports["kdv-burgers"]["research"]
    verified_branches = [
        candidate["id"]
        for trial in kdv["hypotheses"]
        if trial["degree"] == 2
        for candidate in trial["candidates"]
        if candidate["status"] == "verified"
    ]
    # The two Riccati realizations of the rational ansatz give the same
    # singular profile. Their separate derivations remain in the report.
    assert len(verified_branches) == 8
    assert len(set(verified_branches)) == 7
    assert set(verified_branches) <= {solution["id"] for solution in kdv["solutions"]}
    reaction = reports["quadratic-reaction"]["research"]["solutions"]
    specialized = [
        solution
        for solution in reaction
        if any(
            c["text"] == "Eq(beta, 0)" for c in solution["verification"]["conditions"]
        )
    ]
    # On beta=0, the duplicate tanh/coth pair collapses, and the regular and
    # singular domains still appear as separate solutions.
    assert len(specialized) >= 7
    assert any(not solution["coordinate_exclusions"] for solution in specialized)
    assert any(solution["coordinate_exclusions"] for solution in specialized)
    assert set(settings.reports_dir.iterdir()) == {
        pdf.with_suffix(f".{extension}")
        for pdf in paths
        for extension in ("pdf", "typ")
    }


@pytest.mark.parametrize("case", CASES)
def test_benchmark_agent_exposes_and_covers_expanded_trials(case):
    request = request_for(case)
    settings = Settings(_env_file=None, max_tool_calls=16)
    provider = FakeProvider(
        [
            StructuredResponse(
                tool_calls=(
                    ToolCall("plan", "list_hypotheses", "{}"),
                    ToolCall(
                        "basis",
                        "solve_with_ansatz",
                        json.dumps(
                            {
                                "auxiliary": "quartic",
                                "family": "laurent",
                                "degree": 2,
                                "coefficients": {"c1": {"mode": "solve"}},
                                "basis": [{"q": -1}, {"q": 2}],
                                "operation": "inspect",
                            }
                        ),
                    ),
                )
            ),
            StructuredResponse(
                tool_calls=(
                    ToolCall("page", "list_hypotheses", '{"offset":12}'),
                    ToolCall("finish", "finish_research", "{}"),
                )
            ),
        ]
    )
    events = []

    async def emit(kind, payload, state):
        events.append((kind, payload, state))

    async def math(payload, _timeout):
        if (
            payload["action"] == "analyze"
            or payload.get("trial", {}).get("operation") == "inspect"
        ):
            return math_json(execute(payload))
        return {"status": "inconsistent", "coefficient_system": []}

    result = asyncio.run(
        conduct(request, settings.limits(request.search_budget), emit, math, provider)
    )
    assert result == ("budget_exhausted", "tool_calls")
    assert request.expand_auxiliary_search
    messages, schemas, _ = provider.requests[0]
    context = json.loads(messages[1]["content"])
    assert "name" not in context["equation"]
    assert context["max_degree"] == 4
    catalog = {law["id"]: law["weights"] for law in context["available_auxiliaries"]}
    assert set(catalog) == {
        "riccati",
        "logistic",
        "jacobi",
        "weierstrass",
        "cubic",
        "quartic",
    }
    assert {"mixed", "laurent", "elliptic_derivative"} <= set(catalog["quartic"])
    solve_schema = next(
        s["function"]["parameters"]
        for s in schemas
        if s["function"]["name"] == "solve_with_ansatz"
    )
    assert {
        "basis",
        "coefficients",
        "integrate",
        "root_degree",
        "jacobi_form",
    } <= solve_schema["properties"].keys()
    assert any(
        s["function"]["name"] == "list_hypotheses" for s in provider.requests[1][1]
    )
    assert any(
        event[0] == "hypothesis_previewed" and event[1]["status"] == "inspected"
        for event in events
    )
    assert not any(event[0] == "tool_error" for event in events)
    coverage = events[-1][2]["hypothesis_coverage"]
    assert coverage["planned"] > coverage["attempted"]
    groups = coverage["groups"]
    attempted = events[-1][2]["hypotheses"]
    assert len({item["auxiliary"] for item in attempted}) >= 4
    assert any(item["group"] != "base" for item in attempted)
    if context["first_integral_available"]:
        assert groups["first_integral"]["planned"] > 0
    for group in (
        "parametric_riccati",
        "parametric_cubic",
        "parametric_quartic",
        "mixed",
        "laurent",
        "jacobi_forms",
    ):
        assert groups[group]["planned"] > 0


def reference_coverage(reference: dict, run: dict) -> tuple[int, int]:
    """Measure proved recovery of an earlier verified profile set off the search path."""
    problem = (
        "kind",
        "expression",
        "dependent",
        "independent",
        "assumptions",
        "traveling_wave",
    )
    if any(
        reference["input"]["equation"].get(key) != run["input"]["equation"].get(key)
        for key in problem
    ):
        raise ValueError(
            "reference and experiment require the same equation and assumptions"
        )

    def verified(report):
        return [
            item
            for item in report["research"]["solutions"]
            if item["verification"]["status"] == "verified"
            and item["verification"]["residual"]["text"] == "0"
        ]

    def domain(identity):
        return (
            identity["interval"],
            *(
                tuple(
                    sorted(
                        json.dumps(item["ast"], sort_keys=True)
                        for item in identity[group]
                    )
                )
                for group in ("conditions", "relations", "exclusions")
            ),
        )

    by_domain = {}
    actual = verified(run)
    ids = {item["id"] for item in actual}
    for item in actual:
        identity = item.get("solution_identity")
        if identity and identity["profile"]["ast"]:
            by_domain.setdefault(domain(identity), []).append(identity)
    expected = verified(reference)
    matched = 0
    for item in expected:
        if item["id"] in ids:
            matched += 1
            continue
        identity = item.get("solution_identity")
        if not identity or not identity["profile"]["ast"]:
            continue
        conditions = [
            item["ast"]
            for group in ("conditions", "relations")
            for item in identity[group]
        ]
        exclusions = [item["ast"] for item in identity["exclusions"]]
        for candidate in by_domain.get(domain(identity), []):
            try:
                left, right, guards, excluded = decode(
                    {
                        "op": "Tuple",
                        "args": [
                            identity["profile"]["ast"],
                            candidate["profile"]["ast"],
                            {"op": "Tuple", "args": conditions},
                            {"op": "Tuple", "args": exclusions},
                        ],
                    }
                )
            except ValueError:
                continue
            if (
                profile_relation(
                    left,
                    right,
                    tuple(guards),
                    tuple(guards),
                    tuple(excluded),
                    tuple(excluded),
                    {},
                )
                == "equivalent"
            ):
                matched += 1
                break
    return matched, len(expected)


def test_reference_coverage_compares_profile_identity_and_domain():
    x = sp.Symbol("x", real=True)
    zero = math_json(sp.S.Zero)
    data = {"input": {"equation": {"kind": "ode", "expression": "y1+y**2-1"}}}

    def candidate(identity, formula, exclusions):
        return {
            "id": identity,
            "verification": {"status": "verified", "residual": zero},
            "solution_identity": math_json(
                {
                    "profile": formula,
                    "conditions": (),
                    "relations": (),
                    "exclusions": exclusions,
                    "interval": None,
                }
            ),
        }

    reference = {**data, "research": {"solutions": [candidate("a", sp.coth(x), (x,))]}}
    run = {**data, "research": {"solutions": [candidate("b", 1 / sp.tanh(x), (x,))]}}
    assert reference_coverage(reference, run) == (1, 1)
    run["research"]["solutions"] = [candidate("c", 1 / sp.tanh(x), ())]
    assert reference_coverage(reference, run) == (0, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--mode",
        choices=("heuristic", "agent", "llm_extension", "random_extension", "baseline"),
        default="heuristic",
    )
    modes.add_argument(
        "--offline",
        action="store_true",
        help="Alias for the default heuristic search",
    )
    parser.add_argument(
        "--compare-reference",
        type=Path,
        nargs=2,
        metavar=("REFERENCE_JSON", "RUN_JSON"),
        help="Measure recovery against a verified archive, using symbolic profile comparison",
    )
    options = parser.parse_args()
    if options.compare_reference:
        reference, run = (
            json.loads(path.read_bytes()) for path in options.compare_reference
        )
        matched, total = reference_coverage(reference, run)
        print(f"{matched}/{total} verified reference profiles recovered.")
        raise SystemExit(0)
    settings = Settings()
    if options.mode in {"agent", "llm_extension"} and (
        not settings.deepseek_api_key
        or not settings.deepseek_api_key.get_secret_value().strip()
    ):
        raise SystemExit(
            "DEEPSEEK_API_KEY is required to regenerate the agent reports."
        )
    requests = (
        request_for(case).model_copy(update={"mode": options.mode}) for case in CASES
    )
    asyncio.run(regenerate_reports(settings, requests=requests))
