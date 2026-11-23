"""JSON frontend for the public mathematical API."""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import sympy as sp

from . import (CandidateSolution, EquationSpec, Limits, ReductionSpec, SEMError, Source, V, W, Z,
               build_ansatz, build_coefficient_system, get_auxiliary, list_auxiliary_equations,
               optik_branch, reduce_to_ode, solve_exact, verify_explicit, verify_solution)
from .parsing import MathParser, checked_name


def _structured(value):
    if isinstance(value, sp.Basic):
        return sp.sstr(value)
    if is_dataclass(value):
        return {field.name: _structured(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _structured(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_structured(item) for item in value]
    return value


def _limits(config):
    return Limits(**config.get("limits", {}))


def _parameter_symbols(names, reserved):
    names = tuple(map(checked_name, names))
    if len(set(names)) != len(names) or set(names).intersection(reserved):
        raise SEMError("parameter names must be unique and distinct from fields and coordinates")
    return tuple(sp.Symbol(name, real=True) for name in names)


def _model(configuration):
    limits = _limits(configuration)
    data = configuration["equation"]
    names = tuple(map(checked_name, data["independent"]))
    dependent_name = checked_name(data["dependent"])
    if len(names) != len(set(names)) or dependent_name in names:
        raise SEMError("the field and coordinates must have distinct names")
    coordinates = tuple(sp.Symbol(name, real=True) for name in names)
    dependent = sp.Function(dependent_name)(*coordinates)
    parameters = _parameter_symbols(data.get("parameters", []), (*names, dependent_name))
    parser = MathParser((*coordinates, *parameters), dependent, limits)
    source = Source(**data["source"]) if "source" in data else None
    equation = EquationSpec(parser.parse(data["expression"]), coordinates, dependent, parameters,
                            tuple(map(parser.parse, data.get("assumptions", ()))),
                            tuple(map(parser.parse, data.get("constraints", ()))),
                            source, data.get("kind", "ode"))
    if equation.kind == "ode":
        if "reduction" in configuration:
            raise SEMError("wave reduction applies to a PDE")
        return equation, None, parameters, coordinates[0]
    options = dict(configuration.get("reduction", {}))
    z = sp.Symbol(checked_name(options.pop("coordinate", "z")), real=True)
    wave_parameters = _parameter_symbols(options.pop("parameters", ()),
                                         (*names, dependent_name, *map(str, parameters), str(z)))
    parameters += wave_parameters
    parser = MathParser(parameters, limits=limits)
    for key in ("k", "omega", "shift", "speed", "integration_constant"):
        if key in options:
            options[key] = parser.parse(options[key])
    options["constraints"] = tuple(map(parser.parse, options.get("constraints", ())))
    return equation, ReductionSpec(**options, z=z), parameters, z


def _ansatz_input(configuration, parameters, z, limits):
    data = configuration["auxiliary"]
    extra = _parameter_symbols(data.get("symbols", ()), (*map(str, parameters), str(z), str(W), str(V)))
    parameters += extra
    parameter_parser = MathParser(parameters, limits=limits)
    auxiliary = get_auxiliary(data["id"], {key: parameter_parser.parse(value)
                                         for key, value in data.get("parameters", {}).items()}, z=z)
    ansatz = build_ansatz(auxiliary, **configuration.get("ansatz", {"family": "polynomial", "order": 1}),
                          limits=limits)
    branch = None
    if "branch" in data:
        options = dict(data["branch"])
        name = options.pop("name")
        pi = MathParser((*parameters, W), limits=limits)
        if name == "optik_parametric":
            for key, value in options.items():
                if key != "coordinate_method":
                    options[key] = pi.parse(value)
            for key in ("sign", "direction"):
                if key in options:
                    if options[key] not in (sp.S.One, sp.S.NegativeOne):
                        raise SEMError(f"{key} must be ±1")
                    options[key] = int(options[key])
            branch = optik_branch(auxiliary, **options)
        else:
            for key in ("shift", "velocity"):
                if key in options:
                    options[key] = pi.parse(options[key])
            if "initial" in options:
                options["initial"] = tuple(map(pi.parse, options["initial"]))
            branch = next((item for item in auxiliary.solution_branches(**options) if item.name == name), None)
            if branch is None:
                raise SEMError(f"unknown or inapplicable branch: {name}")
    symbols = {*parameters, *ansatz.coefficients}
    symbols.update(auxiliary.polynomial.free_symbols - {W})
    if branch:
        for item in (*branch.conditions, branch.expression, branch.stationary, *(branch.initial or ())):
            if item is not None:
                symbols.update(item.free_symbols - {W, V, z})
    by_name = {}
    for symbol in symbols:
        if str(symbol) in by_name and by_name[str(symbol)] != symbol:
            raise SEMError(f"ambiguous symbol name: {symbol}")
        by_name[str(symbol)] = symbol
    return auxiliary, ansatz, branch, by_name


def _solve(configuration):
    limits = _limits(configuration)
    equation, wave, parameters, z = _model(configuration)
    reduced = reduce_to_ode(equation, wave, limits) if wave else equation
    if wave:
        parameters = tuple(dict.fromkeys((*parameters, *reduced.equation.parameters)))
    auxiliary, ansatz, branch, symbols = _ansatz_input(configuration, parameters, z, limits)
    unknowns = tuple(symbols[name] for name in configuration["unknowns"]) if "unknowns" in configuration else None
    system = build_coefficient_system(reduced, auxiliary, ansatz, unknowns, limits=limits, branch=branch)
    return solve_exact(system, limits)


def _verify(configuration):
    equation, wave, parameters, z = _model(configuration)
    limits = _limits(configuration)
    if "profile" in configuration:
        parser = MathParser((*parameters, z), limits=limits)
        substitutions = {next(symbol for symbol in parameters if str(symbol) == name): parser.parse(value)
                         for name, value in configuration.get("substitutions", {}).items()}
        checks = tuple(map(parser.parse, configuration.get("conditions", ())))
        return verify_explicit(equation, parser.parse(configuration["profile"]), wave, values=substitutions,
                               limits=limits, conditions=checks)
    auxiliary, ansatz, branch, symbols = _ansatz_input(configuration, parameters, z, limits)
    parser = MathParser(symbols.values(), limits=limits)
    substitutions = {symbols[name]: parser.parse(value) for name, value in configuration.get("substitutions", {}).items()}
    conditions = tuple(map(parser.parse, configuration.get("conditions", ())))
    candidate = CandidateSolution(ansatz, auxiliary, substitutions, branch=branch, reduction=wave,
                                  conditions=conditions)
    return verify_solution(equation, candidate, limits=limits)


def _benchmark(configuration):
    expected = configuration.get("expected_ansatz")
    started = perf_counter()
    result = _solve(configuration)
    elapsed = perf_counter()-started
    matched = None
    if expected is not None:
        parser = MathParser((W, V, Z))
        target = parser.parse(expected)
        matched = any(sp.simplify(item.ansatz.expression.subs(item.substitutions)-target) == 0
                      for item in result.candidates)
    return {"status": result.status, "matched_expected": matched, "elapsed_seconds": elapsed, "result": result}


def _read(path):
    with Path(path).open(encoding="utf-8") as handle:
        source = handle.read(262145)
    if len(source) > 262144:
        raise SEMError("JSON configuration exceeds the size budget")
    data = json.loads(source)
    if not isinstance(data, dict):
        raise SEMError("expected a JSON configuration object")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sem-core")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the eight registered auxiliary equations")
    for name in ("solve", "verify", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("config", nargs="?" if name == "benchmark" else None,
                             help="path to a JSON configuration")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = {"equations": list_auxiliary_equations()}
        else:
            if args.config is None:
                from importlib.resources import files

                config = json.loads(files("sem_core").joinpath("data/fisher.json").read_text(encoding="utf-8"))
            else:
                config = _read(args.config)
            result = {"solve": _solve, "verify": _verify, "benchmark": _benchmark}[args.command](config)
        print(json.dumps(_structured(result), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, RecursionError, StopIteration) as exc:
        print(json.dumps({"status": "invalid_input", "diagnostics": [str(exc) or type(exc).__name__]},
                         ensure_ascii=False))
        return 2
    if args.command == "solve":
        return 0 if result.status == "solved" else 1
    if args.command == "verify":
        return 0 if result.status in {"exact_verified", "conditional_exact"} else 1
    if args.command == "benchmark":
        return 0 if result["status"] == "solved" and result["matched_expected"] is not False else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
