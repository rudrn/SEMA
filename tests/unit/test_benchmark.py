import argparse
from pathlib import Path

import pytest

from sema.application.contracts import MAX_REQUEST_BYTES
from sema.benchmark import main, prepare_request, problem
from sema.config import Settings
from sema.storage.database import open_database


def test_benchmark_validates_final_mode_and_stage_budgets():
    options = argparse.Namespace(
        seed=42,
        wall_seconds=90,
        tool_seconds=10,
        cas_seconds=60,
        prefix_calls=2,
        tool_calls=7,
        agent_steps=4,
        heuristic_cas_seconds=30,
        open_extension=False,
    )
    source = problem(Path("benchmarks/fisher.json"), blind=False)
    request = prepare_request(source, "heuristic_then_agent", 2, options)
    assert request.extension_seed == 43
    assert "log_derivative" in request.ansatz_families
    assert request.search_budget.heuristic_cas_seconds == 30
    prefix = prepare_request(source, "heuristic", 2, options, prefix=True)
    assert prefix.search_budget.heuristic_cas_seconds is None
    assert prefix.search_budget.tool_calls == 2
    assert source["mode"] == "deterministic"


def test_invalid_input_rejected_before_benchmark_start(tmp_path):
    bad = tmp_path / "large.json"
    bad.write_bytes(b" " * (MAX_REQUEST_BYTES + 1))
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "benchmarks/fisher.json",
                str(bad),
                "--modes",
                "heuristic",
                "--data-dir",
                str(tmp_path / "run"),
            ]
        )
    assert exc.value.code == 2
    assert not (tmp_path / "run").exists()


def test_new_database_releases_unused_pages(tmp_path):
    engine = open_database(
        Settings(_env_file=None, data_dir=tmp_path, database_url=None)
    )
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE sample (body BLOB)")
            conn.exec_driver_sql("INSERT INTO sample VALUES (zeroblob(1048576))")
            before = conn.exec_driver_sql("PRAGMA page_count").scalar_one()
        with engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM sample")
        with engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA page_count").scalar_one() < before
    finally:
        engine.dispose()


def test_report_and_queue_agree_on_aliases_and_distinct_parameterizations():
    from copy import deepcopy

    from sema.application.report import build_report
    from sema.tools.catalog import pending_hypotheses

    trial = {"auxiliary": "riccati", "family": "polynomial", "weight": 1}
    separate = dict(trial, trial_key="different", canonical_key="another")
    analysis = {
        "admissible_hypotheses": [
            trial,
            dict(trial, trial_key="original"),
            dict(trial, trial_key="alias"),
            dict(trial, trial_key="renamed", canonical_key="same"),
            separate,
        ]
    }
    hypotheses = [
        {
            "id": "h",
            "auxiliary": "riccati",
            "degree": 1,
            "status": "timeout",
            "trial_key": "original",
            "aliases": [{"trial_key": "alias"}],
            "canonical_key": "same",
        }
    ]
    row = {
        "input": {},
        "limits": {"max_degree": 4},
        "status": "budget_exhausted",
        "research": {"analysis": analysis, "hypotheses": hypotheses},
    }
    original = deepcopy(row)
    report = build_report(row, [])
    assert row == original
    assert pending_hypotheses(analysis, hypotheses) == [separate]
    assert report["skipped_hypotheses"] == [
        dict(separate, status="skipped", reason="execution_ended")
    ]
    assert report["algebraic_completeness"] == "unresolved"
