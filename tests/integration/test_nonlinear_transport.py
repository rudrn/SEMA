import asyncio
from pathlib import Path

import sympy as sp

from sema.application.contracts import ResearchRequest
from sema.application.process import MathProcess
from sema.application.research import conduct
from sema.config import Settings
from sema.utils.serialization import decode


def test_nonlinear_transport_profiles_satisfy_the_original_pde():
    case = Path("benchmarks/cases/nonlinear_transport.json")
    request = ResearchRequest.model_validate_json(case.read_bytes())
    snapshot = {}

    async def record(kind, payload, research):
        snapshot.update(research)

    status, _ = asyncio.run(
        conduct(
            request,
            Settings().limits(request.search_budget),
            record,
            MathProcess(),
            None,
        )
    )
    assert status == "completed"
    assert snapshot["analysis"]["logistic_degrees"] == [1]
    assert snapshot["solutions"]

    x, t, z0 = sp.symbols("x t z0", real=True)
    exponential = sp.Symbol("exponential", positive=True)
    phase_coefficients = snapshot["analysis"]["evidence"]["phase_coefficients"]
    assert [entry["solve_for"] for entry in phase_coefficients] == [["k"], ["omega"]]
    for solution in snapshot["solutions"]:
        assert solution["type"] == "nonconstant"
        assert solution["verification"]["status"] == "verified"
        relations = [decode(item["ast"]) for item in solution["parameter_relations"]]
        values = {item.lhs.name: sp.simplify(item.rhs) for item in relations}
        assert values["k"].is_positive is True
        phase = values["k"] * x + values["omega"] * t - z0
        profile = decode(solution["profile"]["ast"])
        residual = (
            profile.diff(x, 2)
            + 6 * profile * profile.diff(x)
            + profile * (profile - 1) * (3 * profile + 4)
            - profile.diff(t)
        )
        replacements = {}
        for atom in residual.atoms(sp.exp):
            exponent = sp.expand(atom.args[0])
            multiple = -exponent.coeff(z0)
            assert multiple.is_Integer and sp.expand(exponent - multiple * phase) == 0
            replacements[atom] = exponential**multiple
        assert sp.cancel(residual.xreplace(replacements), extension=sp.sqrt(3)) == 0
