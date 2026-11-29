"""Exhaustive reports for the seven PDE benchmarks.

Execute this file directly to regenerate the project reports through DeepSeek.
Pytest runs the same search and report checks without network access.
"""

import asyncio
import json
from pathlib import Path

import sympy as sp

from sema.application.contracts import ResearchRequest
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.llm.base import Provider, StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.mathematics.conditions import zero_under
from sema.mathematics.parser import parse_equation
from sema.mathematics.simplest_equations.elliptic import QuarticQ, QuarticQPrime
from sema.reporting.files import archive_path, report_path
from sema.utils.serialization import decode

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
            assert first_pdf.read_bytes() != second_pdf.read_bytes()
            assert visible.read_bytes() == second_pdf.read_bytes()
            assert set(settings.reports_dir.iterdir()) == {
                visible,
                visible.with_suffix(".typ"),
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
        report = archive_path(
            settings.report_archive_dir, document["id"], "md"
        ).read_text()
        assert "### Trials without a verified solution" in report
        for number, hypothesis in enumerate(document["research"]["hypotheses"], 1):
            assert (f"### Hypothesis {number}." in report) == (
                hypothesis["status"] == "verified"
            )
        assert any(
            event["kind"] == "hypothesis_finished" for event in document["events"]
        )
    search_calls = [messages for messages, tools, _ in provider.requests if tools]
    assert len(search_calls) == 2
    assert search_calls[0] == search_calls[1]
    summary = json.loads(search_calls[1][1]["content"])
    assert summary["hypotheses"] == summary["verified"] == []


def check_equation_report(
    settings: Settings, request: ResearchRequest, report: dict
) -> Path:
    assert report["status"] == "completed", report["reason"]
    research = report["research"]
    coverage = research["hypothesis_coverage"]
    assert coverage["planned"] >= 2 and coverage["attempted"] == coverage["planned"]
    solutions = research["solutions"]
    assert solutions, request.equation.name
    for solution in solutions:
        assert solution["type"] == "nonconstant"
        assert solution["verification"]["status"] == "verified"
        check_parameterized_pde(
            request.equation, solution, decode(solution["profile"]["ast"])
        )

    source = archive_path(settings.report_archive_dir, report["id"], "md").read_text()
    assert request.source is not None
    assert (
        f"equation ({request.source.equation_number}), page {request.source.page}"
        in source
    )
    assert "Omitted elimination steps" not in source
    for number, hypothesis in enumerate(research["hypotheses"], 1):
        assert (f"### Hypothesis {number}." in source) == (
            hypothesis["status"] == "verified"
        )
    if request.source.specialization:
        assert "Specialization imposed before the search." in source.split("## 2.")[0]
    if request.equation.name == "modified-kdv-burgers":
        assert "also has formal roots" in source
        assert any(
            decode(solution["profile"]["ast"]).has(sp.cosh) for solution in solutions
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
    settings: Settings, provider: Provider | None = None
) -> list[Path]:
    reports = []
    async with running_manager(settings, provider=provider) as manager:
        for case in CASES:
            request = request_for(case)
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
    provider = FakeProvider([finish, StructuredResponse()] * len(CASES))
    settings = Settings(
        _env_file=None, data_dir=tmp_path, reports_dir=tmp_path / "reports"
    )
    paths = asyncio.run(regenerate_reports(settings, provider))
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
        for candidate in trial["candidates"]
        if candidate["status"] == "verified"
    ]
    # The two Riccati realizations of the rational ansatz give the same
    # singular profile. Their separate derivations remain in the report.
    assert len(verified_branches) == 8
    assert len(set(verified_branches)) == len(kdv["solutions"]) == 7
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
    assert len(specialized) == 7
    assert any(not solution["coordinate_exclusions"] for solution in specialized)
    assert any(solution["coordinate_exclusions"] for solution in specialized)
    assert set(settings.reports_dir.iterdir()) == set(paths) | {
        pdf.with_suffix(".typ") for pdf in paths
    }


if __name__ == "__main__":
    settings = Settings()
    if (
        not settings.deepseek_api_key
        or not settings.deepseek_api_key.get_secret_value().strip()
    ):
        raise SystemExit(
            "DEEPSEEK_API_KEY is required to regenerate the agent reports."
        )
    asyncio.run(regenerate_reports(settings))
