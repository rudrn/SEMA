"""Map the existing JSON schema to typed SEM operations."""

from __future__ import annotations

from dataclasses import replace

import sympy as sp

from sem_core.ansatz import build_ansatz
from sem_core.application import SolveProblem, benchmark_problem, solve_problem, symbols_by_name
from sem_core.domain import (CandidateSolution, EquationSpec, Limits, ReductionSpec, SEMError,
                             SolveResult, Source, VerificationResult, V, W)
from sem_core.exact import verify_explicit, verify_solution
from sem_core.exact.system import coefficient_symbols
from sem_core.parsing import MathParser, checked_name
from sem_core.simplest import get_auxiliary, optik_branch
from sem_core.symbolic.reduction import default_integration_constant, wave_coordinates


def solve_json(configuration: dict, limits: Limits) -> SolveResult:
    return solve_problem(_solve_problem(configuration, limits), limits=limits)


def verify_json(configuration: dict, limits: Limits) -> VerificationResult:
    equation, wave, parameters, z = _read_model(configuration, limits)
    if "profile" in configuration:
        parser = MathParser((*parameters, z), limits=limits)
        substitutions = _read_substitutions(configuration, parser, symbols_by_name(parameters))
        conditions = _read_conditions(configuration, parser, "conditions")
        return verify_explicit(equation, parser.parse(configuration["profile"]), wave, values=substitutions,
                               limits=limits, conditions=conditions)

    auxiliary, ansatz, branch, parameters = _read_ansatz(configuration, parameters, z, limits)
    symbols = symbols_by_name(set(parameters) | coefficient_symbols(equation, auxiliary, ansatz, branch))
    parser = MathParser(symbols.values(), limits=limits)
    substitutions = _read_substitutions(configuration, parser, symbols)
    conditions = _read_conditions(configuration, parser, "conditions")
    candidate = CandidateSolution(ansatz, auxiliary, substitutions, branch=branch, reduction=wave,
                                  conditions=conditions)
    return verify_solution(equation, candidate, limits=limits)


def benchmark_json(configuration: dict, limits: Limits) -> dict:
    problem = _solve_problem(configuration, limits)
    expected = configuration.get("expected_ansatz")
    if expected is not None:
        expected = MathParser((W, V, problem.auxiliary.z), limits=limits).parse(expected)
    report = benchmark_problem(problem, expected, limits=limits)
    return {"status": report.result.status, "matched_expected": report.matched_expected,
            "elapsed_seconds": report.elapsed_seconds, "result": report.result}


def _solve_problem(configuration, limits):
    equation, wave, parameters, z = _read_model(configuration, limits)
    if wave is not None and wave.integrate:
        # Bind the constant before parsing auxiliary coefficients that can refer to it.
        constant = wave.integration_constant
        if constant is None:
            coordinate, phase, _conditions = wave_coordinates(equation, wave)
            constant = default_integration_constant(equation, coordinate, phase)
            wave = replace(wave, integration_constant=constant)
        parameters = tuple(dict.fromkeys((*parameters, *constant.free_symbols)))
    auxiliary, ansatz, branch, _parameters = _read_ansatz(configuration, parameters, z, limits)
    unknowns = _array(configuration["unknowns"], "unknowns") if "unknowns" in configuration else None
    if unknowns is not None and any(not isinstance(name, str) for name in unknowns):
        raise SEMError("unknowns must contain symbol names")
    return SolveProblem(equation, auxiliary, ansatz, reduction=wave, unknowns=unknowns, branch=branch)


def _read_model(configuration, limits):
    data = _object(configuration["equation"], "equation")
    names = tuple(map(checked_name, _array(data["independent"], "independent")))
    dependent_name = checked_name(data["dependent"])
    if len(names) != len(set(names)) or dependent_name in names:
        raise SEMError("the field and coordinates must have distinct names")
    coordinates = tuple(sp.Symbol(name, real=True) for name in names)
    dependent = sp.Function(dependent_name)(*coordinates)
    parameters = _parameter_symbols(data.get("parameters", ()), (*names, dependent_name))
    parser = MathParser((*coordinates, *parameters), dependent, limits)
    source = Source(**_object(data["source"], "source")) if "source" in data else None
    equation = EquationSpec(
        parser.parse(data["expression"]), coordinates, dependent, parameters,
        _read_conditions(data, parser, "assumptions"), _read_conditions(data, parser, "constraints"),
        source, data.get("kind", "ode"),
    )
    if equation.kind == "ode":
        if "reduction" in configuration:
            raise SEMError("wave reduction applies to a PDE")
        return equation, None, parameters, coordinates[0]
    wave, parameters = _read_reduction(configuration, names, dependent_name, parameters, limits)
    return equation, wave, parameters, wave.z


def _read_reduction(configuration, coordinate_names, dependent_name, parameters, limits):
    options = dict(_object(configuration.get("reduction", {}), "reduction"))
    z = sp.Symbol(checked_name(options.pop("coordinate", "z")), real=True)
    parameters += _parameter_symbols(options.pop("parameters", ()),
                                     (*coordinate_names, dependent_name, *map(str, parameters), str(z)))
    parser = MathParser(parameters, limits=limits)
    for name in ("k", "omega", "shift", "speed", "integration_constant"):
        if name in options:
            options[name] = parser.parse(options[name])
    options["constraints"] = _read_conditions(options, parser, "constraints")
    return ReductionSpec(**options, z=z), parameters


def _read_ansatz(configuration, parameters, z, limits):
    data = _object(configuration["auxiliary"], "auxiliary")
    parameters += _parameter_symbols(data.get("symbols", ()), (*map(str, parameters), str(z), str(W), str(V)))
    parser = MathParser(parameters, limits=limits)
    coefficients = _object(data.get("parameters", {}), "auxiliary.parameters")
    auxiliary = get_auxiliary(data["id"], {key: parser.parse(value) for key, value in coefficients.items()}, z=z)
    options = _object(configuration.get("ansatz", {"family": "polynomial", "order": 1}), "ansatz")
    ansatz = build_ansatz(auxiliary, **options, limits=limits)
    branch = None
    if "branch" in data:
        branch = _read_branch(auxiliary, data["branch"], MathParser((*parameters, W), limits=limits))
    return auxiliary, ansatz, branch, parameters


def _read_branch(auxiliary, data, parser):
    options = dict(_object(data, "auxiliary.branch"))
    name = options.pop("name")
    if name == "optik_parametric":
        return _read_optik_branch(auxiliary, options, parser)
    for key in ("shift", "velocity"):
        if key in options:
            options[key] = parser.parse(options[key])
    if "initial" in options:
        options["initial"] = tuple(map(parser.parse, _array(options["initial"], "auxiliary.branch.initial")))
    for branch in auxiliary.solution_branches(**options):
        if branch.name == name:
            return branch
    raise SEMError(f"unknown or inapplicable branch: {name}")


def _read_optik_branch(auxiliary, options, parser):
    for key, value in options.items():
        if key != "coordinate_method":
            options[key] = parser.parse(value)
    for key in ("sign", "direction"):
        if key in options:
            if options[key] not in (sp.S.One, sp.S.NegativeOne):
                raise SEMError(f"{key} must be ±1")
            options[key] = int(options[key])
    return optik_branch(auxiliary, **options)


def _read_substitutions(configuration, parser, symbols):
    data = _object(configuration.get("substitutions", {}), "substitutions")
    if unknown := data.keys() - symbols.keys():
        raise SEMError(f"undeclared substitutions: {', '.join(sorted(unknown))}")
    return {symbols[name]: parser.parse(value) for name, value in data.items()}


def _read_conditions(data, parser, field):
    return tuple(map(parser.parse, _array(data.get(field, ()), field)))


def _parameter_symbols(names, reserved):
    names = tuple(map(checked_name, _array(names, "parameter names")))
    if len(set(names)) != len(names) or set(names).intersection(reserved):
        raise SEMError("parameter names must be unique and distinct from fields and coordinates")
    return tuple(sp.Symbol(name, real=True) for name in names)


def _object(value, field):
    if not isinstance(value, dict):
        raise SEMError(f"{field} must be an object")
    return value


def _array(value, field):
    if not isinstance(value, (list, tuple)):
        raise SEMError(f"{field} must be an array")
    return tuple(value)
