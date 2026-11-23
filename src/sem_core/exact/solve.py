"""Bounded symbolic solving and verification in an isolated process."""

from __future__ import annotations

from dataclasses import replace

import sympy as sp
from sympy.polys.polyerrors import PolynomialError
from sympy.solvers.solveset import NonlinearError
from sem_core_utils.workers import run_stream

from sem_core.domain import CandidateSolution, Limits, SolveResult
from sem_core.domain.conditions import (conflicts, denominator_conditions, specialize_conditions,
                                        unique_conditions)
from .candidates import materialize
from .verify import verify_solution


def _solutions(equations, unknowns):
    if not equations or not unknowns:
        return ([{}] if not equations else []), not equations
    try:
        matrix, rhs = sp.linear_eq_to_matrix(equations, unknowns)
    except NonlinearError:
        pass
    else:
        solution = sp.linsolve((matrix, rhs), unknowns)
        # Fixed symbols can take special values that change the matrix rank.
        complete = not (matrix.free_symbols | rhs.free_symbols)
        if solution is sp.S.EmptySet:
            return [], complete
        return [dict(zip(unknowns, row)) for row in solution], complete

    result = sp.solve(equations, unknowns, dict=True)
    if result:
        return result, False
    try:
        basis = sp.groebner(equations, *unknowns)
        contradiction = any(poly.as_expr() == 1 for poly in basis.polys)
    except (PolynomialError, NotImplementedError, ValueError):
        contradiction = False
    return [], contradiction and not (set().union(*(expr.free_symbols for expr in equations)) - set(unknowns))


def _worker(sender, system, limits):
    try:
        equations = tuple(item for item in system.equations if item != 0)
        if conflicts(system.constraints) or any(item.is_number and item.is_zero is False for item in equations):
            sender.send(("done", "no_solution", ()))
            return
        usable = tuple(item for item in equations if item.free_symbols.intersection(system.unknowns))
        assignments, exhausted = _solutions(usable, system.unknowns)
        incomplete = False
        valid_count = 0
        for assignment in assignments:
            assignment = {key: value for key, value in assignment.items() if key != value}
            if any(value.is_real is False for key, value in assignment.items() if key.is_real):
                continue
            solved_constraints = tuple(sp.Eq(sp.factor(equation.subs(assignment, simultaneous=True)), 0)
                                       for equation in equations)
            constraints = unique_conditions(specialize_conditions(system.constraints, assignment),
                                            solved_constraints,
                                            *(denominator_conditions(value) for value in assignment.values()))
            if conflicts(constraints):
                continue
            original = system.reduction.original if system.reduction else system.equation
            free = set(system.fixed_parameters) | set(system.unknowns).difference(assignment)
            free.update(symbol for value in assignment.values() for symbol in value.free_symbols)
            candidate = CandidateSolution(system.ansatz, system.auxiliary, assignment,
                                          tuple(sorted(free, key=sp.default_sort_key)), system.branch,
                                          conditions=constraints, reduction=system.reduction)
            auxiliary, expression, branch = materialize(candidate)
            if branch is None and expression.has(auxiliary.w, auxiliary.v):
                incomplete = True
                continue
            verification = verify_solution(original, candidate, limits=limits)
            if verification.status in {"exact_verified", "conditional_exact"} and system.reduction:
                # Confirm the integration constant and any reduced side
                # conditions in addition to the independent original PDE.
                ode_verification = verify_solution(system.equation, candidate, limits=limits)
                if ode_verification.status not in {"exact_verified", "conditional_exact"}:
                    verification = ode_verification
            if verification.status in {"exact_verified", "conditional_exact"}:
                valid_count += 1
                candidate = replace(candidate, branch=branch, domain=branch.domain if branch else sp.S.Reals)
                sender.send(("candidate", candidate, verification))
            elif verification.status != "rejected":
                incomplete = True
        status = "solved" if valid_count else "no_solution" if exhausted and not incomplete else "inconclusive"
        sender.send(("done", status, ("symbolic solving is not guaranteed to be exhaustive",) if not exhausted else ()))
    except NotImplementedError as exc:
        sender.send(("done", "unsupported", (str(exc),)))
    except Exception as exc:
        sender.send(("done", "inconclusive", (f"{type(exc).__name__}: {exc}",)))
    finally:
        sender.close()


def solve_exact(system, limits=Limits()):
    if len(system.unknowns) > limits.max_unknowns:
        return SolveResult("unsupported", diagnostics=("unknown count exceeds configured limit",))
    if limits.timeout_seconds <= 0:
        return SolveResult("timeout", diagnostics=("symbolic time budget expired",))
    try:
        for equation in system.equations:
            limits.check_expression(equation)
    except ValueError as exc:
        return SolveResult("unsupported", diagnostics=(str(exc),))
    messages, expired = run_stream(_worker, (system, limits), limits.timeout_seconds)
    candidates = []
    verifications = []
    status = "inconclusive"
    diagnostics = ("symbolic worker exited without a result",)
    for tag, first, second in messages:
        if tag == "done":
            status, diagnostics = first, second
        else:
            candidates.append(first)
            verifications.append(second)
    if expired:
        status, diagnostics = "timeout", ("symbolic time budget expired",)
    return SolveResult(status, tuple(candidates), diagnostics, tuple(verifications))
