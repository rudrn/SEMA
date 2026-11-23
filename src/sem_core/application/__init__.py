"""Solving a selected mathematical problem from any transport."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import sympy as sp

from sem_core.domain import (AnsatzSpec, AuxiliaryBranch, AuxiliarySpec, EquationSpec, Limits,
                             ReductionSpec, SEMError, SolveResult)
from sem_core.exact import build_coefficient_system, solve_exact
from sem_core.exact.system import coefficient_symbols
from sem_core.symbolic import reduce_to_ode


@dataclass(frozen=True)
class SolveProblem:
    equation: EquationSpec
    auxiliary: AuxiliarySpec
    ansatz: AnsatzSpec
    reduction: ReductionSpec | None = None
    unknowns: tuple[sp.Symbol, ...] | tuple[str, ...] | None = None
    branch: AuxiliaryBranch | None = None


@dataclass(frozen=True)
class BenchmarkResult:
    result: SolveResult
    matched_expected: bool | None
    elapsed_seconds: float


def solve_problem(problem: SolveProblem, *, limits: Limits = Limits()) -> SolveResult:
    """Reduce a wave, collect the requested coefficients, and verify the solutions."""
    equation = problem.equation
    if problem.reduction is not None:
        reduced = reduce_to_ode(equation, problem.reduction, limits)
        equation = reduced.equation
    else:
        reduced = equation
    unknowns = problem.unknowns
    if unknowns and isinstance(unknowns[0], str):
        # Reduction may introduce a new integration constant eligible for selection.
        table = symbols_by_name(coefficient_symbols(equation, problem.auxiliary, problem.ansatz, problem.branch))
        try:
            unknowns = tuple(table[name] for name in unknowns)
        except KeyError as exc:
            raise SEMError(f"unknown coefficient or parameter: {exc.args[0]}") from exc
    system = build_coefficient_system(reduced, problem.auxiliary, problem.ansatz, unknowns,
                                      limits=limits, branch=problem.branch)
    return solve_exact(system, limits)


def benchmark_problem(problem: SolveProblem, expected: sp.Expr | None = None, *,
                      limits: Limits = Limits()) -> BenchmarkResult:
    started = perf_counter()
    result = solve_problem(problem, limits=limits)
    elapsed = perf_counter() - started
    matched = None
    if expected is not None:
        matched = any(sp.simplify(candidate.ansatz.expression.subs(candidate.substitutions) - expected) == 0
                      for candidate in result.candidates)
    return BenchmarkResult(result, matched, elapsed)


def symbols_by_name(symbols) -> dict[str, sp.Symbol]:
    names = {}
    for symbol in symbols:
        name = str(symbol)
        if name in names and names[name] != symbol:
            raise SEMError(f"ambiguous symbol name: {name}")
        names[name] = symbol
    return names
