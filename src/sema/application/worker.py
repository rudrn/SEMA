"""Entry point for bounded mathematical work. Stdin and stdout carry JSON."""

import json
import sys
from dataclasses import asdict, replace

import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import EquationSpec
from sema.mathematics.balance import complex_amplitude_pair, dominant_balances
from sema.mathematics.equation import InvalidEquation, UnsupportedMath
from sema.mathematics.exposition import equation_evidence, original_latex
from sema.mathematics.parser import parse_equation, parse_scalars
from sema.mathematics.reduction import reduce
from sema.mathematics.search import solve_ansatz
from sema.mathematics.simplest_equations import configure
from sema.utils.serialization import math_json

MAX_OUTPUT = 2_000_000


def execute(payload: dict) -> dict:
    spec = EquationSpec.model_validate(payload["equation"])
    wave = spec.traveling_wave
    equation = parse_equation(
        spec.expression,
        spec.dependent,
        spec.independent,
        spec.parameters,
        spec.assumptions,
        (str(wave.k), str(wave.omega)) if wave else None,
    )
    if payload["action"] == "analyze":
        if equation.phase is None:
            return {
                "status": "reduction_required",
                "phase_origin": "unselected",
                "evidence": {
                    "original_latex": original_latex(equation, spec.dependent)
                },
                "conditions": equation.conditions,
                "diagnostic": "no profile reduction selected",
            }
        residual, jets = reduce(equation)
        balances = dominant_balances(equation, include_excluded=True)
        eligible = [item for item in balances if item.status != "excluded"]
        orders = sorted(
            {int(item.pole_order) for item in eligible if item.pole_order.is_Integer}
        )
        return {
            "status": "analyzed",
            "phase": equation.phase,
            "phase_origin": payload.get(
                "phase_origin", "input" if wave else "original_coordinate"
            ),
            "reduced_equation": residual,
            "evidence": equation_evidence(
                equation, spec.dependent, residual, jets, spec.solve_for
            ),
            "order": len(jets) - 1,
            "conditions": equation.conditions,
            "balances": [asdict(item) for item in eligible],
            "excluded_balances": [
                {**asdict(item), "formal_roots": complex_amplitude_pair(item.leading)}
                for item in balances
                if item.status == "excluded"
            ],
            "pole_orders": orders,
            "logistic_degrees": orders,
            "diagnostic": None
            if orders
            else "no compatible positive integer pole balance",
            "diagnostic_code": None if orders else "unsupported_balance",
        }
    if payload["action"] == "solve" and 0 <= payload["degree"] <= 8:
        if equation.phase is None:
            if payload["degree"]:
                return {
                    "status": "unsupported",
                    "reason": "no profile reduction selected",
                }
            # A constant candidate has zero derivatives in both original coordinates.
            equation = replace(equation, phase=sp.S.Zero)
        parameters, conditions = parse_scalars(
            payload.get("auxiliary_parameters", {}), equation.parameters
        )
        family = payload.get("family", "polynomial")
        results = [
            solve_ansatz(
                equation,
                auxiliary,
                payload["degree"],
                spec.solve_for,
                family,
                conditions,
            )
            for auxiliary in configure(payload["auxiliary"], parameters)
        ]
        return (
            results[0]
            if len(results) == 1
            else {
                "status": "verified"
                if any(result["status"] == "verified" for result in results)
                else "inconclusive"
                if any(result["status"] == "inconclusive" for result in results)
                else results[0]["status"],
                "components": results,
                "candidates": [
                    item for result in results for item in result.get("candidates", [])
                ],
                "inconsistent_branches": sum(
                    result.get("inconsistent_branches", 0) for result in results
                ),
                "unresolved_branches": sum(
                    result.get("unresolved_branches", 0) for result in results
                ),
            }
        )
    raise ValueError("unknown worker action")


def main() -> None:
    try:
        result = execute(json.load(sys.stdin))
        output = json.dumps(math_json(result), ensure_ascii=False, allow_nan=False)
        if len(output.encode()) > MAX_OUTPUT:
            raise UnsupportedMath("artifact exceeds the output size limit")
    except UnsupportedMath as error:
        output = json.dumps({"status": "unsupported", "reason": str(error)})
    except (InvalidEquation, ValidationError):
        output = json.dumps(
            {"status": "invalid_equation", "reason": "invalid equation"}
        )
    except (ArithmeticError, ValueError, NotImplementedError, KeyError):
        output = json.dumps(
            {"status": "inconclusive", "reason": "symbolic operation failed"}
        )
    sys.stdout.write(output)


if __name__ == "__main__":
    main()
