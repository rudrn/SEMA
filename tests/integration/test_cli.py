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
