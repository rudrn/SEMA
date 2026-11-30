from pathlib import Path

import pytest
import sympy as sp
from compare_publications import (
    ORACLES,
    Oracle,
    S,
    compare_oracle,
    historical_recovery,
    published_recovery,
)

from sema.application.contracts import ResearchRequest
from sema.mathematics.parser import parse_equation
from sema.mathematics.reduction import reduce
from sema.mathematics.simplest_equations import Q, configure
from sema.utils.serialization import math_json

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.mark.parametrize("oracle", ORACLES, ids=[item.source for item in ORACLES])
def test_each_publication_reference_satisfies_its_original_oracle_equation(oracle):
    filename = oracle.case.replace("-", "_") + ".json"
    request = ResearchRequest.model_validate_json((BENCHMARKS / filename).read_bytes())
    spec = request.equation
    equation = parse_equation(
        spec.expression,
        spec.dependent,
        spec.independent,
        spec.parameters,
        spec.assumptions,
        None,
    )
    residual, jets = reduce(equation)
    if oracle.law is None:
        derivatives = [oracle.profile.diff(S, i) for i in range(len(jets))]
        assert (
            sp.cancel(
                residual.xreplace(dict(zip(jets, derivatives, strict=True))).rewrite(
                    sp.exp
                )
            )
            == 0
        )
    else:
        (law,) = configure(
            "quartic", {f"c{i}": oracle.law.coeff(Q, i) for i in range(5)}
        )
        derivatives = [oracle.profile]
        for _ in jets[1:]:
            derivatives.append(law.derivative(derivatives[-1]))
        assert (
            law.normal_form(
                residual.xreplace(dict(zip(jets, derivatives, strict=True)))
            )
            == 0
        )


def test_post_run_oracle_distinguishes_match_inclusion_and_no_result():
    phase = sp.Dummy("xi", real=True)
    amplitude = sp.Symbol("amplitude", real=True)
    broad = Oracle("control", "arbitrary nonzero amplitude", amplitude / sp.cosh(S))
    narrow = Oracle("control", "unit amplitude", 1 / sp.cosh(S))

    def candidate(expr, conditions=()):
        return math_json(
            {
                "phase_profile": expr,
                "phase_symbol": phase,
                "verification": {"status": "verified", "residual": sp.S.Zero},
                "solution_identity": {"conditions": conditions, "relations": ()},
            }
        )

    assert compare_oracle(narrow, candidate(1 / sp.cosh(phase))) == "equivalent"
    assert (
        compare_oracle(
            narrow, candidate(amplitude / sp.cosh(phase), (sp.Ne(amplitude, 0),))
        )
        == "more_general"
    )
    assert compare_oracle(broad, candidate(1 / sp.cosh(phase))) == "special_case"
    assert compare_oracle(narrow, candidate(sp.sin(phase))) == "unestablished"
    name = ORACLES[0].case
    assert list(
        published_recovery(
            {"input": {"equation": {"name": name}}, "research": {"solutions": []}}
        ).values()
    ) == ["not_found"]


def test_historical_recovery_traces_unresolved_equivalent_hypotheses():
    def run(hypotheses, solutions, families, plan=()):
        return {
            "input": {"equation": {"expression": "y1-y"}},
            "status": "budget_exhausted",
            "research": {
                "hypotheses": hypotheses,
                "solutions": solutions,
                "solution_families": families,
                "analysis": {"admissible_hypotheses": plan},
            },
        }

    alias = {"trial_key": "source"}
    old = run(
        [{"id": "h1", **alias}],
        [{"id": "s1", "hypothesis_id": "h1"}],
        [{"realizations": [{"id": "s1"}]}],
    )
    representative = {"trial_key": "rep", "aliases": [alias]}
    assert historical_recovery(old, run([], [], [], [representative])) == {
        "budget_not_reached": 1
    }
    trial = {
        "trial_key": "rep",
        "catalog_equivalences": [alias],
        "status": "inconclusive",
    }
    assert historical_recovery(old, run([trial], [], [])) == {
        "algebra_unresolved_or_interrupted": 1
    }
