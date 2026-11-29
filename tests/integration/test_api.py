import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from sema.api.app import create_app
from sema.application.contracts import ResearchRequest
from sema.application.run_manager import RunManager
from sema.config import Settings
from sema.llm.base import StructuredResponse, ToolCall
from sema.llm.fake import FakeProvider
from sema.reporting.files import report_path
from sema.storage.database import acquire_scheduler, open_database
from sema.storage.repository import SQLiteRepository

FISHER = Path("tests/fixtures/fisher-fixed-phase.json")
PAYLOAD = json.loads(FISHER.read_bytes())


@asynccontextmanager
async def app_client(settings, **kwargs):
    app = create_app(settings, **kwargs)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            yield client


async def wait_for(client, url, status):
    async with asyncio.timeout(10):
        while True:
            row = (await client.get(url)).json()
            if row["status"] == status:
                return row
            if row.get("finished_at"):
                pytest.fail(f"run did not reach {status}: {row}")
            await asyncio.sleep(0.03)


def test_report_paths_group_runs_of_the_same_equation(tmp_path):
    equation = {**PAYLOAD["equation"], "name": "../Fisher KPP"}
    first = report_path(tmp_path, {"id": str(uuid4()), "input": {"equation": equation}})
    equivalent = {
        **equation,
        "expression": "".join(equation["expression"].split()),
        "traveling_wave": {"k": 1, "omega": 1},
    }
    second = report_path(
        tmp_path, {"id": str(uuid4()), "input": {"equation": equivalent}}
    )
    assert first.parent == second.parent
    assert first.parent.parent == tmp_path
    assert first.name.startswith("fisher-kpp--")
    assert first != second

    other = {**equation, "expression": "ut-uxx"}
    third = report_path(tmp_path, {"id": str(uuid4()), "input": {"equation": other}})
    assert third.parent != first.parent

    unnamed = {**equation, "name": None, "expression": "ut-uxx"}
    fallback = report_path(
        tmp_path, {"id": str(uuid4()), "input": {"equation": unnamed}}
    )
    assert fallback.parent.name.startswith("pde-ut-minus-uxx--")


@pytest.mark.parametrize("mode", ["deterministic", "agent"])
def test_http_fisher_report_and_sse_replay(tmp_path, mode):
    async def scenario():
        settings = Settings(
            data_dir=tmp_path, database_url=None, reports_dir=tmp_path / "reports"
        )
        provider = (
            FakeProvider(
                [
                    StructuredResponse(
                        tool_calls=(
                            ToolCall("solve", "solve_with_ansatz", '{"degree":2}'),
                        )
                    ),
                    StructuredResponse(
                        tool_calls=(ToolCall("done", "finish_research", "{}"),)
                    ),
                    StructuredResponse(
                        model="fake-report-writer",
                        tokens=320,
                        content=json.dumps(
                            {
                                "reduction": "The wave phase reduces the PDE to a profile ODE.",
                                "balance": "The leading terms give pole order two.",
                                "method": "The logistic ansatz yields a polynomial coefficient system.",
                                "outcome": "The original equation has zero residual on the verified branch.",
                            }
                        ),
                    ),
                ]
            )
            if mode == "agent"
            else None
        )
        async with app_client(settings, provider=provider) as client:
            assert (await client.get("/health")).json() == {"status": "ok"}
            response = await client.post("/v1/runs", json={**PAYLOAD, "mode": mode})
            assert response.status_code == 202
            assert response.json()["status"] == "pending"
            run_id = response.json()["run_id"]
            url = "/v1/runs/" + run_id
            row = await wait_for(client, url, "completed")

            solutions = (await client.get(url + "/solutions")).json()["solutions"]
            assert row["verified_solutions"] == len(solutions)
            assert all(
                value["verification"]["status"] == "verified" for value in solutions
            )
            assert any(value["type"] == "nonconstant" for value in solutions)
            report = (
                await client.get(url + "/report", params={"format": "json"})
            ).json()
            assert report["research"]["analysis"]["logistic_degrees"] == [2]
            assert report["protocol"] == {"research": 6, "report": 8}
            assert len(report["source"]["source_sha256"]) == 64
            assert [event["kind"] for event in report["events"][:3]] == [
                "run_created",
                "run_started",
                "equation_analyzed",
            ]
            assert report["events"][1]["payload"]["research_protocol_version"] == 6
            assert report["events"][1]["payload"]["source"] == report["source"]
            assert report["events"][-1]["kind"] == "run_finished"
            markdown_report = (await client.get(url + "/report")).text
            section_order = [
                "## 1. Original equation",
                "## 2. Change of variables",
                "## 3. Dominant balance",
                "## 4. Ansatz",
                "## Run timeline",
                "## Run details",
                "## 5. Verified particular solutions",
            ]
            locations = [markdown_report.index(section) for section in section_order]
            assert locations == sorted(locations)
            assert "Report protocol version 8." in markdown_report
            assert "Research protocol version 6." in markdown_report
            assert report["source"]["source_sha256"] in markdown_report
            problem = markdown_report[locations[0] : locations[1]]
            assert "u_{xx}" in problem
            reduction = markdown_report[locations[1] : locations[2]]
            assert r"$u_{t}$ | $\Omega Y_{1}$" in reduction
            assert r"$u_{xx}$ | $\kappa^{2} Y_{2}$" in reduction
            assert reduction.count("Fixed by the input") == 2
            assert r"\log\frac{1-Q}{Q}=\xi-z_{0}" in markdown_report
            answer = markdown_report[locations[-1] :]
            assert r"u\left(x,t\right) = \frac{1}" in answer
            assert "an arbitrary shift" in answer
            assert answer.count("particular solution ") == len(solutions)
            assert "$-2p = -p-2$" in markdown_report
            assert "## Run timeline" in markdown_report
            assert "$Q^{4}$" in markdown_report
            assert "$a_{2} = 1$" in markdown_report
            assert "Eliminate a variable linearly" in markdown_report
            assert "Contributions to the coefficient" in markdown_report
            assert r"\mathcal{R} \equiv 0" in markdown_report
            if mode == "agent":
                assert "Tool call `solve_with_ansatz`" in markdown_report
                assert report["research"]["report_narrative"]["tokens"] == 320
                assert report["research"]["usage"]["tokens"] == 320
                for paragraph in report["research"]["report_narrative"][
                    "sections"
                ].values():
                    assert paragraph not in markdown_report
                assert (
                    "A separate draft commentary by `fake-report-writer`"
                    in markdown_report
                )
            else:
                assert "report_narrative" not in report["research"]
            pdf = await client.get(url + "/report", params={"format": "pdf"})
            assert pdf.status_code == 200
            assert pdf.headers["content-type"] == "application/pdf"
            assert f"fisher-kpp--{run_id}.pdf" in pdf.headers["content-disposition"]
            assert pdf.content.startswith(b"%PDF-")
            assert pdf.content.rstrip().endswith(b"%%EOF")
            assert (await client.post(url + "/cancel")).status_code == 409

            response = await client.get(url + "/events", headers={"Last-Event-ID": "2"})
            assert response.headers["content-type"].startswith("text/event-stream")
            ids = [
                int(line[4:])
                for line in response.text.splitlines()
                if line.startswith("id: ")
            ]
            assert ids == list(range(3, row["last_event_sequence"] + 1))
            assert "event: run_finished" in response.text
            invalid = await client.get(
                url + "/events", headers={"Last-Event-ID": "invalid"}
            )
            assert invalid.status_code == 422
        path = report_path(settings.reports_dir, report)
        assert path.read_text(encoding="utf-8") == markdown_report
        assert (
            json.loads(path.with_suffix(".input.json").read_bytes()) == report["input"]
        )
        evidence = json.loads(path.with_suffix(".json").read_bytes())
        assert evidence["source"] == report["source"]
        assert evidence["research"]["solutions"] == solutions
        assert "report_narrative" not in evidence["research"]
        draft = path.with_suffix(".commentary.md")
        if mode == "agent":
            body = draft.read_text()
            assert body.startswith("# Draft commentary")
            for paragraph in report["research"]["report_narrative"][
                "sections"
            ].values():
                assert paragraph in body
        else:
            assert not draft.exists()
        pdf_path = path.with_suffix(".pdf")
        assert pdf_path.read_bytes() == pdf.content
        path.write_text(markdown_report + "\nManual note.\n", encoding="utf-8")
        pdf_path.unlink()
        async with app_client(settings) as client:
            assert (await client.get(url)).json()["status"] == "completed"
            assert (await client.get(url + "/solutions")).json()[
                "solutions"
            ] == solutions
            assert path.read_text(encoding="utf-8").endswith("Manual note.\n")
            assert (await client.get(url + "/report")).text == path.read_text()
            assert not pdf_path.exists()
            regenerated = await client.get(url + "/report", params={"format": "pdf"})
            assert regenerated.status_code == 200
            assert pdf_path.read_bytes().startswith(b"%PDF-")
            assert pdf_path.read_bytes() != pdf.content

    asyncio.run(scenario())


def test_http_validation_pending_and_active_cancel(tmp_path):
    async def scenario():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def waiting_math(payload, timeout):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        settings = Settings(
            data_dir=tmp_path,
            database_url=None,
            reports_dir=tmp_path / "reports",
            max_concurrent_runs=1,
            max_pending_runs=1,
        )
        async with app_client(settings, math=waiting_math) as client:
            assert (await client.get(f"/v1/runs/{uuid4()}")).status_code == 404
            invalid = {
                **PAYLOAD,
                "equation": {**PAYLOAD["equation"], "expression": "invalid(u)"},
            }
            assert (await client.post("/v1/runs", json=invalid)).status_code == 422
            assert (
                await client.post("/v1/runs", content=b" " * 65537)
            ).status_code == 413

            first = (
                "/v1/runs/"
                + (await client.post("/v1/runs", json=PAYLOAD)).json()["run_id"]
            )
            await asyncio.wait_for(started.wait(), 5)
            assert (await client.get("/health")).status_code == 200
            assert (await client.get(first + "/report")).status_code == 409
            assert (
                await client.get(first + "/report", params={"format": "pdf"})
            ).status_code == 409
            queued = (
                "/v1/runs/"
                + (await client.post("/v1/runs", json=PAYLOAD)).json()["run_id"]
            )
            assert (await client.get(queued)).json()["status"] == "pending"
            assert (await client.post("/v1/runs", json=PAYLOAD)).status_code == 429
            assert (await client.post(queued + "/cancel")).json()[
                "status"
            ] == "cancelled"
            assert (await client.post(first + "/cancel")).json()[
                "status"
            ] == "cancelled"
            assert stopped.is_set()
            row = (await client.get(first)).json()
            assert (await client.post(first + "/cancel")).json()[
                "status"
            ] == "cancelled"
            assert (await client.get(first)).json()["last_event_sequence"] == row[
                "last_event_sequence"
            ]
            assert (await client.get(first + "/solutions")).json()["solutions"] == []
            for url in (first, queued):
                info = {"id": url.rsplit("/", 1)[-1], "input": PAYLOAD}
                path = report_path(settings.reports_dir, info)
                assert "Status **run cancelled**" in path.read_text(encoding="utf-8")

    asyncio.run(scenario())


def test_restart_interrupts_running_and_recovers_pending(tmp_path):
    settings = Settings(
        data_dir=tmp_path, database_url=None, reports_dir=tmp_path / "reports"
    )
    engine = open_database(settings)
    repo = SQLiteRepository(engine)
    request = ResearchRequest.model_validate(PAYLOAD)
    limits = asdict(settings.limits(request.search_budget))
    running = repo.create(request.model_dump(mode="json"), limits, 2)["id"]
    repo.claim(running)
    previous = repo.create(request.model_dump(mode="json"), limits, 2)["id"]
    repo.claim(previous)
    repo.finish(previous, "completed", "deterministic_search_finished")
    pending = repo.create(request.model_dump(mode="json"), limits, 2)["id"]

    async def scenario():
        manager = RunManager(repo, settings)
        await manager.start()
        try:
            row = await manager.db(repo.get, running)
            assert row["status"] == "interrupted"
            path = report_path(settings.reports_dir, row)
            assert "Status **run interrupted**" in path.read_text(encoding="utf-8")
            old_row = await manager.db(repo.get, previous)
            assert old_row["status"] == "completed"
            old_path = report_path(settings.reports_dir, old_row)
            assert not old_path.exists()
            assert (await asyncio.wait_for(manager.wait(pending), 10))[
                "status"
            ] == "completed"
            assert not old_path.exists()
        finally:
            await manager.close()

    try:
        asyncio.run(scenario())
    finally:
        engine.dispose()


def test_exclusive_scheduler_lease(tmp_path):
    settings = Settings(data_dir=tmp_path, database_url=None)
    engine = open_database(settings)
    second = open_database(settings)
    lease = acquire_scheduler(engine)
    try:
        with pytest.raises(ValueError, match="already owns"):
            acquire_scheduler(second)
    finally:
        lease.close()
        engine.dispose()
    try:
        acquire_scheduler(second).close()
    finally:
        second.dispose()


def test_cli_same_use_case_and_missing_key(tmp_path):
    script = Path("bin/run_agent.py").resolve()
    environment = {
        **os.environ,
        "DATA_DIR": str(tmp_path),
        "DATABASE_URL": "sqlite://",
        "REPORTS_DIR": str(tmp_path / "reports"),
        "DEEPSEEK_API_KEY": "",
    }
    for mode, expected in [("deterministic", "completed"), ("agent", "failed")]:
        process = subprocess.run(
            [
                sys.executable,
                str(script),
                str(FISHER.resolve()),
                "--mode",
                mode,
                "--format",
                "json",
            ],
            env=environment,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert process.returncode == (0 if mode == "deterministic" else 1), (
            process.stderr
        )
        result = json.loads(process.stdout)
        assert result["status"] == expected
        saved_report = report_path(tmp_path / "reports", result)
        label = "search completed" if expected == "completed" else "run failed"
        assert f"Status **{label}**" in saved_report.read_text(encoding="utf-8")
        assert saved_report.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
        if mode == "agent":
            assert "DEEPSEEK_API_KEY" in result["reason"]

    process = subprocess.run(
        [sys.executable, str(script), str(FISHER.resolve()), "--format", "pdf"],
        env=environment,
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    path = Path(process.stdout.strip())
    assert path.parent.parent == tmp_path / "reports"
    assert path.parent.name.startswith("fisher-kpp--")
    assert path.stem.startswith("fisher-kpp--")
    assert path.read_bytes().startswith(b"%PDF-")
