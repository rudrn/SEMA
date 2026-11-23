import pytest
import sympy as sp

from sem_core import EquationSpec, LimitError, Limits, ReductionSpec, W, build_ansatz, get_auxiliary
from sem_core.adapters.json_codec import decode_request, encode_response
from sem_core.adapters.json_requests import solve_json
from sem_core.application import SolveProblem, solve_problem


def test_typed_problem_runs_without_cli_or_json():
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    equation = EquationSpec(u.diff(t) - u.diff(x), (x, t), u, kind="pde")
    auxiliary = get_auxiliary("logistic", {"k": 1})
    ansatz = build_ansatz(auxiliary, "polynomial", 1)

    result = solve_problem(SolveProblem(equation, auxiliary, ansatz, reduction=ReductionSpec(omega=1)))

    assert result.status == "solved"
    assert result.candidates[0].ansatz.expression.diff(W) == ansatz.coefficients[1]
    assert result.candidates[0].substitutions == {ansatz.coefficients[1]: 0}
    assert result.verifications[0].residual == 0


def test_json_solve_can_name_the_generated_integration_constant():
    configuration = {
        "equation": {"kind": "pde", "independent": ["x", "t"], "dependent": "u",
                     "expression": "D(u(x,t),x,2) - (2*u(x,t)-1)*D(u(x,t),x)"},
        "reduction": {"integrate": True},
        "auxiliary": {"id": "logistic", "parameters": {"k": "1+C1"}},
        "ansatz": {"family": "polynomial", "order": 1},
        "unknowns": ["a0", "a1", "C1"],
    }
    result = solve_json(configuration, Limits())

    assert result.status == "solved", result
    a0, a1, constant = sp.symbols("a0 a1 C1", real=True)
    assert any(candidate.substitutions == {a0: 0, a1: 1, constant: 0} for candidate in result.candidates)
    assert '"residual": "0"' in encode_response(result)


def test_payload_limit_counts_bytes_before_decoding():
    payload = '{"description":"Фишер"}'.encode("utf-8")

    assert decode_request(payload, max_bytes=len(payload)) == {"description": "Фишер"}
    with pytest.raises(LimitError, match="size budget"):
        decode_request(payload, max_bytes=len(payload) - 1)
