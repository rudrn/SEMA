"""Entry point for bounded mathematical work. Stdin and stdout carry JSON."""

import json
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from time import monotonic

import sympy as sp
from pydantic import ValidationError

from sema.application.contracts import EquationSpec
from sema.application.trial import FixedCoefficient, SolveArgs
from sema.mathematics.algebraic_solver import OperationTimer
from sema.mathematics.balance import complex_amplitude_pair, dominant_balances
from sema.mathematics.equation import InvalidEquation, UnsupportedMath
from sema.mathematics.exposition import equation_evidence, original_latex
from sema.mathematics.parser import parse_equation, parse_scalars
from sema.mathematics.profiling import Profile
from sema.mathematics.reduction import energy_polynomial, first_integral, reduce
from sema.mathematics.search import solve_ansatz
from sema.mathematics.simplest_equations import Q, configure
from sema.mathematics.simplest_equations.elliptic import Jacobi
from sema.mathematics.simplest_equations.root import RootAuxiliary
from sema.mathematics.solution_identity import profile_relation, proves_same_profile
from sema.utils.serialization import decode, math_json

MAX_OUTPUT = 32 * 1024 * 1024


@contextmanager
def operation_timer(seconds: float) -> Iterator[None]:
    if seconds <= 0:
        raise TimeoutError("algebraic operation deadline reached")
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expire(*_):
        raise TimeoutError("algebraic operation deadline reached")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def execute(payload: dict, *, timer: OperationTimer | None = None) -> dict:
    if payload["action"] == "compare":
        left, right, *conditions = decode(
            {
                "op": "Tuple",
                "args": [payload["left"], payload["right"], *payload["conditions"]],
            }
        )
        equivalent = proves_same_profile(left, right, tuple(conditions))
        return {"status": "equivalent" if equivalent else "unproved"}
    if payload["action"] == "compare_families":
        left, right, source, target, source_exclusions, target_exclusions = decode(
            {"op": "Tuple", "args": payload["profiles"]}
        )
        values = payload.get("specialize", {})
        symbols = {item.name: item for item in left.free_symbols if not item.is_Dummy}
        if not values.keys() <= symbols.keys():
            return {"status": "unproved", "reason": "unknown family parameter"}
        exact, guards = parse_scalars(
            {key: str(value) for key, value in values.items()}, {}
        )
        if guards:
            return {"status": "unproved", "reason": "conditional specialization"}
        mapping = {symbols[key]: value for key, value in exact.items()}
        relationship = profile_relation(
            left,
            right,
            tuple(source),
            tuple(target),
            tuple(source_exclusions),
            tuple(target_exclusions),
            mapping,
            continuity=payload.get("limit", False),
        )
        return {"status": relationship, "specialize": exact}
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
        try:
            first_integral_available = first_integral(residual, jets) is not None
        except UnsupportedMath:
            first_integral_available = False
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
            "first_integral_available": first_integral_available,
            "conditions": equation.conditions,
            "balances": [asdict(item) for item in eligible],
            "excluded_balances": [
                {**asdict(item), "formal_roots": complex_amplitude_pair(item.leading)}
                for item in balances
                if item.status == "excluded"
            ],
            "pole_orders": orders,
            "fractional_pole_orders": [
                {
                    "pole_order": item.pole_order,
                    "power_substitution": item.pole_order,
                    "proposed_pole_order": sp.S.One,
                }
                for item in eligible
                if item.pole_order.is_Rational and not item.pole_order.is_Integer
            ],
            "logistic_degrees": orders,
            "diagnostic": None
            if orders
            else "no compatible positive integer pole balance",
            "diagnostic_code": None if orders else "unsupported_balance",
        }
    if payload["action"] == "solve" and 0 <= payload["degree"] <= 8:
        trial = SolveArgs.model_validate(
            payload.get("trial", {"degree": payload["degree"]})
        )
        if equation.phase is None:
            if payload["degree"] and trial.operation != "inspect":
                return {
                    "status": "unsupported",
                    "reason": "no profile reduction selected",
                }
            # A constant candidate has zero derivatives in both original coordinates.
            equation = replace(equation, phase=sp.S.Zero)
        raw_parameters = dict(payload.get("auxiliary_parameters", {}))
        if trial.jacobi_form is not None:
            for i in range(5):
                raw_parameters.pop(f"p{i}", None)
            defaults = [
                raw_parameters.pop(key)
                for key in ("m", "cn_modulus", "dn_modulus")
                if key in raw_parameters
            ]
            key = "m" if trial.jacobi_form == "sn" else f"{trial.jacobi_form}_modulus"
            raw_parameters[key] = defaults[0] if defaults else "1/2"
        symbols = dict(equation.parameters)
        unknowns = list(spec.solve_for)
        for key, coefficient in sorted(trial.coefficients.items()):
            if isinstance(coefficient, FixedCoefficient):
                raw_parameters[key] = str(coefficient.value)
                continue
            name = f"aux_{key}"
            occupied = {
                *symbols,
                spec.dependent,
                *spec.independent,
                equation.shift.name,
            }
            while name in occupied:
                name += "_"
            symbols[name] = sp.Symbol(name, real=True)
            raw_parameters[key] = name
            if coefficient.mode == "solve":
                unknowns.append(name)
        parameters, conditions = parse_scalars(raw_parameters, symbols)
        equation = replace(equation, parameters=symbols)
        family = payload.get("family", "polynomial")
        if trial.auxiliary == "energy":
            if parameters:
                rhs = sum(parameters.get(f"c{i}", sp.S.Zero) * Q**i for i in range(9))
            else:
                try:
                    rhs, constant = energy_polynomial(equation, Q)
                except (UnsupportedMath, sp.PolynomialError) as error:
                    return {"status": "unsupported", "reason": str(error)}
                if constant is not None:
                    symbols[constant.name] = constant
            laws = (Jacobi("energy", 1, rhs, 2),)
        else:
            laws = configure(payload["auxiliary"], parameters)
        if trial.root_degree is not None:
            if (
                family != "polynomial"
                or not trial.degree
                or any(item.velocity or item.log_derivative for item in trial.basis)
            ):
                return {
                    "status": "unsupported",
                    "reason": "power substitution needs a polynomial basis",
                }
            laws = tuple(RootAuxiliary.from_law(law, trial.root_degree) for law in laws)

        def saved(key: str, index: int) -> sp.Tuple | None:
            packets = payload.get(key) or []
            if index >= len(packets) or packets[index] is None:
                return None
            try:
                packet = decode(packets[index])
            except ValueError:
                return None
            return packet if isinstance(packet, sp.Tuple) else None

        timings = Profile()
        verification_seconds = payload.get("verification_seconds")
        verification_deadline = (
            monotonic() + verification_seconds
            if verification_seconds is not None
            else None
        )
        results = [
            solve_ansatz(
                equation,
                auxiliary,
                payload["degree"],
                unknowns,
                family,
                conditions,
                integrate_profile=trial.integrate
                or (spec.first_integral and spec.kind == "pde"),
                require_integral=trial.integrate,
                timings=timings,
                branch_seconds=payload["branch_seconds"] / len(laws)
                if "branch_seconds" in payload
                else None,
                verification_deadline=verification_deadline,
                operation_timer=timer,
                extend_domain=payload.get("extend_domain", False),
                prepared=saved("prepared_systems", index),
                unresolved_systems=saved("unresolved_systems", index),
                elements=tuple(
                    (item.q, item.velocity, item.log_derivative) for item in trial.basis
                ),
                expression=trial.model_dump()["expression"],
                profile_power=trial.profile_power,
                denominator_degree=trial.denominator_degree,
                exact_weight=trial.exact_weight,
                operation=trial.operation,
                elimination=trial.elimination,
                auxiliary_parameter_names=frozenset(symbols)
                - frozenset(spec.parameters),
            )
            for index, auxiliary in enumerate(laws)
        ]
        statuses = {result["status"] for result in results}
        results[0]["profiling"] = dict(timings.seconds)
        combined_status = next(
            (
                status
                for status in (
                    "verified",
                    "inconclusive",
                    "unsupported",
                    "inconsistent",
                )
                if status in statuses
            ),
            results[0]["status"],
        )
        return (
            results[0]
            if len(results) == 1
            else {
                "status": combined_status
                if trial.operation == "solve"
                else next(
                    (
                        status
                        for status in ("inspected", "constructed")
                        if status in statuses
                    ),
                    results[0]["status"],
                ),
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
        result = execute(json.load(sys.stdin), timer=operation_timer)
        output = json.dumps(math_json(result), ensure_ascii=False, allow_nan=False)
        if len(output.encode()) > MAX_OUTPUT:
            omitted = 0
            for component in result.get("components", [result]):
                for branch in component.get("unresolved_systems", []):
                    if branch.pop("elimination_steps", None):
                        omitted += 1
            if omitted:
                # The residual equations, guards and substitutions remain resumable.
                result["omitted_unresolved_traces"] = omitted
                output = json.dumps(
                    math_json(result), ensure_ascii=False, allow_nan=False
                )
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
