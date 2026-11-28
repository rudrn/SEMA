import sympy as sp

from .algebraic_solver import solve
from .equation import Equation, conditions_unique
from .reduction import bounded, reduce
from .simplest_equations import AuxiliaryEquation, Q
from .verification import verify

MAX_REPORTED_ELIMINATIONS = 12
MAX_REPORTED_STEP_OPERATIONS = 100


def _simplify_numeric_values(
    values: dict[sp.Symbol, sp.Expr],
) -> dict[sp.Symbol, sp.Expr]:
    return {
        symbol: sp.simplify(value)
        if value.is_number and sp.count_ops(value) <= 32
        else value
        for symbol, value in values.items()
    }


def _leading_contradiction(
    system: tuple[sp.Expr, ...], leading: sp.Symbol
) -> dict | None:
    for power, expression in zip(range(len(system) - 1, -1, -1), system, strict=True):
        terms = sp.Poly(expression, leading).terms()
        if len(terms) == 1:
            (exponent,), coefficient = terms[0]
            if exponent > 0 and coefficient.is_zero is False:
                return {
                    "power": power,
                    "equation": expression,
                    "implies": sp.Eq(leading, 0, evaluate=False),
                }
    return None


def solve_ansatz(
    equation: Equation, auxiliary: AuxiliaryEquation, degree: int, solve_for: list[str]
) -> dict:
    residual, jets = reduce(equation)
    coefficients = tuple(sp.Dummy(f"a{i}", real=True) for i in range(degree + 1))
    ansatz = sum(value * Q**power for power, value in enumerate(coefficients))
    derivatives = [ansatz]
    for _ in jets[1:]:
        derivatives.append(auxiliary.derivative(derivatives[-1]))
        bounded(derivatives[-1])
    substituted = residual.xreplace(dict(zip(jets, derivatives, strict=True)))
    bounded(substituted)
    system = tuple(sp.Poly(substituted, Q).all_coeffs())
    conditions = equation.conditions
    if degree:
        scales = [
            equation.phase.diff(coordinate) for coordinate in equation.coordinates
        ]
        conditions = conditions_unique(
            conditions,
            (sp.Ne(coefficients[-1], 0), sp.Or(*(sp.Ne(value, 0) for value in scales))),
        )
    unknowns = (*coefficients, *(equation.parameters[name] for name in solve_for))
    algebra = solve(system, unknowns, conditions)
    candidates = []
    for branch in algebra.branches:
        values = _simplify_numeric_values(branch.values)
        polynomial = sp.expand(ansatz.subs(values, simultaneous=True))
        verification = verify(equation, ansatz, auxiliary, values, branch.conditions)
        phase = equation.phase.subs(values, simultaneous=True)
        profile = polynomial.xreplace({Q: auxiliary.profile(phase, equation.shift)})
        steps = [
            {"kind": step.kind, "equation": step.equation, "relations": step.relations}
            for step in branch.steps
            if sum(
                sp.count_ops(item)
                for item in (step.equation, *step.relations)
                if item is not None
            )
            <= MAX_REPORTED_STEP_OPERATIONS
        ][:MAX_REPORTED_ELIMINATIONS]
        candidates.append(
            {
                "type": "nonconstant" if degree else "constant",
                "polynomial": polynomial,
                "profile": profile,
                "shift": equation.shift if profile.has(equation.shift) else None,
                "coefficient_relations": [
                    sp.Eq(coefficient, values[coefficient], evaluate=False)
                    for coefficient in coefficients
                    if coefficient in values
                ],
                "free_coefficients": [
                    coefficient
                    for coefficient in coefficients
                    if coefficient not in values
                ],
                "elimination_steps": steps,
                "omitted_eliminations": len(branch.steps) - len(steps),
                "parameter_relations": [
                    sp.Eq(parameter, values[parameter], evaluate=False)
                    for parameter in equation.parameters.values()
                    if parameter in values
                ],
                "domain": "real coordinates and real parameters satisfying the listed conditions",
                "verification": {
                    "status": verification.status,
                    "residual": verification.residual,
                    "substituted_residual": verification.substituted_residual,
                    "substitutions": [
                        {"orders": orders, "value": value}
                        for orders, value in verification.substitutions
                    ],
                    "coefficient_sums": [
                        {"power": power, "terms": terms, "sum": total}
                        for power, terms, total in verification.coefficient_sums
                    ],
                    "conditions": verification.conditions,
                    "method": "logistic_chain_rule",
                    "reason": verification.reason,
                },
            }
        )
    inconsistent = sum(
        item["count"] for item in algebra.failures if item["status"] == "inconsistent"
    )
    unresolved = sum(
        item["count"] for item in algebra.failures if item["status"] == "inconclusive"
    )
    leading_contradiction = (
        _leading_contradiction(system, coefficients[-1])
        if degree and not candidates
        else None
    )
    return {
        "status": "verified"
        if any(c["verification"]["status"] == "verified" for c in candidates)
        else "inconclusive"
        if unresolved
        or any(c["verification"]["status"] == "inconclusive" for c in candidates)
        else "inconsistent",
        "auxiliary": auxiliary.id,
        "auxiliary_relation": auxiliary.rhs,
        "degree": degree,
        "ansatz": ansatz,
        "leading_condition": sp.Ne(coefficients[-1], 0) if degree else None,
        "leading_contradiction": leading_contradiction,
        "ansatz_derivatives": derivatives[1:3],
        "coefficient_system": system,
        "candidates": candidates,
        "branch_failures": algebra.failures,
        "inconsistent_branches": inconsistent,
        "unresolved_branches": unresolved,
    }
