import json
from pathlib import Path
import subprocess
import sys

import pytest
import sympy as sp

from sem_core.domain import SEMError
from sem_core.parsing import MathParser


ROOT = Path(__file__).resolve().parents[2]


def _cli(*arguments, cwd=None):
    return subprocess.run([sys.executable, "-m", "sem_core.cli", *arguments], cwd=cwd,
                          capture_output=True, text=True, timeout=30)


def test_cli_imports_outside_repository_and_solves_package_benchmark(tmp_path):
    listed = _cli("list", cwd=tmp_path)
    assert listed.returncode == 0, listed.stderr
    assert len(json.loads(listed.stdout)["equations"]) == 8
    result = _cli("benchmark", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["matched_expected"] is True
    checked = _cli("verify", str(ROOT/"benchmarks/fisher_verify.json"), cwd=tmp_path)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert json.loads(checked.stdout)["residual"] == "0"


@pytest.mark.parametrize("invalid", ["open(1)", "x.__class__", "x[0]", "(lambda: x)()",
                                    "[x]", "D(x,x)", "2**(2**20)", "1/0", "True"])
def test_restricted_math_parser(invalid):
    x = sp.Symbol("x", real=True)
    parser = MathParser((x,))
    with pytest.raises(SEMError):
        parser.parse(invalid)


def test_decimal_input_preserves_rationals():
    x = sp.Symbol("x", real=True)
    parser = MathParser((x,))
    assert parser.parse("0.125*x+3e-2") == x/8+sp.Rational(3, 100)


def test_cli_reports_request_above_configured_limit(tmp_path, monkeypatch):
    config = json.loads((ROOT/"src/sem_core/data/fisher.json").read_text(encoding="utf-8"))
    config["limits"] = {"max_derivative": 3}
    request = tmp_path/"fisher.json"
    request.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("SEM_MAX_DERIVATIVE", "2")

    result = _cli("solve", str(request), cwd=tmp_path)

    assert result.returncode == 2, result.stderr
    message = json.loads(result.stdout)
    assert message["status"] == "invalid_input"
    assert "limits.max_derivative" in message["diagnostics"][0]


def test_cli_reports_payload_above_configured_size(tmp_path, monkeypatch):
    monkeypatch.setenv("SEM_MAX_REQUEST_BYTES", "32")

    result = _cli("benchmark", cwd=tmp_path)

    assert result.returncode == 2, result.stderr
    assert json.loads(result.stdout) == {
        "status": "invalid_input", "diagnostics": ["JSON configuration exceeds the size budget"],
    }


def test_cli_uses_package_settings_when_working_directory_has_conf_py(tmp_path):
    (tmp_path/"conf.py").write_text('raise RuntimeError("unrelated configuration")\n', encoding="utf-8")

    result = _cli("benchmark", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["matched_expected"] is True
