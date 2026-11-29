from dataclasses import replace

import sympy as sp

from .algebraic_solver import Branch, solve
from .equation import Conditions, Equation, conditions_unique
from .reduction import bounded, reduce
from .simplest_equations import AuxiliaryEquation, Q, V
from .simplest_equations.base import Profile
from .simplest_equations.elliptic import JacobiSN, JacobiSNPrime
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
    system: tuple[tuple[sp.Expr, sp.Expr], ...], leading: sp.Symbol
) -> dict | None:
    for monomial, expression in system:
        terms = sp.Poly(expression, leading).terms()
        if len(terms) == 1:
            (exponent,), coefficient = terms[0]
            if exponent > 0 and coefficient.is_zero is False:
                return {
                    "monomial": monomial,
                    "power": int(monomial.as_powers_dict().get(Q, 0)),
                    "equation": expression,
                    "implies": sp.Eq(leading, 0, evaluate=False),
                }
    return None


def _candidate(
    equation: Equation,
    auxiliary: AuxiliaryEquation,
    polynomial: sp.Expr,
    coefficients: tuple[sp.Symbol, ...],
    branch: Branch,
    values: dict[sp.Symbol, sp.Expr],
    realization: Profile,
    phase_probe: sp.Symbol,
    nonconstant: bool,
    requires_q: bool,
) -> dict:
    realization_conditions = realization.conditions
    if (
        realization.initial_value is not None
        and realization.initial_velocity is not None
    ):
        initial = {Q: realization.initial_value, V: realization.initial_velocity}
        at_initial_phase = auxiliary.derivative(polynomial).xreplace(initial)
        realization_conditions = conditions_unique(
            realization_conditions, (sp.Ne(at_initial_phase, 0),)
        )
        if requires_q:
            realization_conditions = conditions_unique(
                realization_conditions, (sp.Ne(realization.initial_value, 0),)
            )
    verification = verify(
        equation,
        polynomial,
        auxiliary,
        values,
        conditions_unique(branch.conditions, realization_conditions),
        nonconstant=nonconstant and realization.initial_value is None,
    )
    realized = {Q: realization.q}
    if polynomial.has(V):
        realized[V] = realization.q.diff(phase_probe)
    profile = polynomial.xreplace(realized)
    exclusions = realization.exclusions
    if requires_q:
        numerator = sp.together(realization.q).as_numer_denom()[0]
        if numerator.is_zero is not False:
            exclusions = (*exclusions, numerator)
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
    result = {
        "type": "nonconstant" if nonconstant else "constant",
        "polynomial": polynomial,
        "profile": profile,
        "auxiliary_profile": realization.q if nonconstant else None,
        "shift": equation.shift if profile.has(equation.shift) else None,
        "coefficient_relations": [
            sp.Eq(coefficient, values[coefficient], evaluate=False)
            for coefficient in coefficients
            if coefficient in values
        ],
        "free_coefficients": [item for item in coefficients if item not in values],
        "elimination_steps": steps,
        "omitted_eliminations": len(branch.steps) - len(steps),
        "parameter_relations": [
            sp.Eq(parameter, values[parameter], evaluate=False)
            for parameter in equation.parameters.values()
            if parameter in values
        ],
        "domain": "real coordinates and real parameters satisfying the listed conditions",
        "coordinate_exclusions": exclusions,
        "interval": realization.interval,
        "implicit_auxiliary": {
            "polynomial": realization.implicit_polynomial,
            "initial_value": realization.initial_value,
            "initial_velocity": realization.initial_velocity,
        }
        if realization.implicit_polynomial is not None
        else None,
        "verification": {
            "status": verification.status,
            "residual": verification.residual,
            "substituted_residual": verification.substituted_residual,
            "reduced_residual": verification.reduced_residual,
            "witness": verification.witness,
            "omitted_substitutions": verification.omitted_substitutions,
            "substitutions": [
                {"orders": orders, "value": value}
                for orders, value in verification.substitutions
            ],
            "coefficient_sums": [
                {
                    "monomial": monomial,
                    "terms": terms,
                    "sum": total,
                    "power": int(monomial.as_powers_dict().get(Q, 0)),
                }
                for monomial, terms, total in verification.coefficient_sums
            ],
            "conditions": tuple(
                c.canonical if isinstance(c, sp.Unequality) else c
                for c in verification.conditions
            ),
            "method": auxiliary.id + "_chain_rule",
            "reason": verification.reason,
        },
    }
    if (
        nonconstant
        and sp.count_ops(profile) <= 32
        and profile.has(sp.exp, sp.tanh, sp.coth)
    ):
        result["canonical_profile"] = sp.cancel(profile.rewrite(sp.exp))
    periodic = profile.atoms(JacobiSN, JacobiSNPrime)
    if auxiliary.id == "jacobi" and periodic:
        # A shift by half a real period negates both sn and its phase derivative.
        reversed_profile = profile.xreplace({term: -term for term in periodic})
        result["canonical_profile"] = min(
            (profile, reversed_profile), key=sp.default_sort_key
        )
    return result


def solve_ansatz(
    equation: Equation,
    auxiliary: AuxiliaryEquation,
    degree: int,
    solve_for: list[str],
    family: str = "polynomial",
    auxiliary_conditions: Conditions = (),
) -> dict:
    basis = auxiliary.basis(degree, family)
    if basis[-1][1] != degree:
        return {
            "status": "unsupported",
            "reason": "no basis monomial at this pole weight",
        }
    coefficients = tuple(sp.Dummy(f"a{i}", real=True) for i in range(len(basis)))
    ansatz = sum(
        value * monomial
        for value, (monomial, _) in zip(coefficients, basis, strict=True)
    )
    leading = tuple(
        value
        for value, (_, weight) in zip(coefficients, basis, strict=True)
        if weight == degree
    )
    leading_condition = (
        sp.Or(*(sp.Ne(value, 0) for value in leading)) if degree else None
    )
    residual, jets = reduce(equation)
    derivatives = [auxiliary.normal_form(ansatz)]
    for _ in jets[1:]:
        derivatives.append(auxiliary.derivative(derivatives[-1]))
        bounded(derivatives[-1])
    substituted = residual.xreplace(dict(zip(jets, derivatives, strict=True)))
    bounded(substituted)
    terms = auxiliary.coefficient_terms(substituted)
    conditions = conditions_unique(
        equation.conditions, auxiliary_conditions, auxiliary.conditions
    )
    if leading_condition is not None:
        scales = [
            equation.profile_phase().diff(coordinate)
            for coordinate in equation.coordinates
        ]
        conditions = conditions_unique(
            conditions,
            (
                leading_condition,
                sp.Or(*(sp.Ne(value, 0) for value in scales)),
            ),
        )
    unknowns = (*coefficients, *(equation.parameters[name] for name in solve_for))
    algebra = solve(tuple(value for _, value in terms), unknowns, conditions)
    candidates = []
    occupied_names = frozenset(
        (*equation.parameters, *(item.name for item in equation.coordinates))
    )
    for branch in algebra.branches:
        values = _simplify_numeric_values(branch.values)
        polynomial = auxiliary.normal_form(ansatz.subs(values, simultaneous=True))
        specialized = replace(
            auxiliary,
            rhs=auxiliary.rhs.subs(values, simultaneous=True),
            velocity=auxiliary.velocity.subs(values, simultaneous=True)
            if auxiliary.velocity is not None
            else None,
        )
        # Build realizations before phase restoration, so Q' is always a phase derivative.
        phase_probe = sp.Dummy("phase", real=True)
        phase = equation.profile_phase().subs(values, simultaneous=True)
        realizations = (
            auxiliary.realizations(
                phase_probe, equation.shift, values, occupied_names=occupied_names
            )
            if degree
            else (Profile(sp.S.Zero),)
        )
        if not realizations:
            algebra.failure("inconsistent", "no real nonconstant auxiliary profile")
        for realization in realizations:
            candidate_auxiliary = specialized
            if (
                auxiliary.id == "jacobi"
                and len(specialized.variables) == 2
                and realization.q.has(sp.tanh, sp.coth)
            ):
                # On the m=1 component realized here, V=1-Q².
                polynomial_on_component = sp.cancel(polynomial.xreplace({V: 1 - Q**2}))
                candidate_auxiliary = replace(specialized, velocity=1 - Q**2)
            else:
                polynomial_on_component = polynomial
            candidate = _candidate(
                equation,
                candidate_auxiliary,
                polynomial_on_component,
                coefficients,
                branch,
                values,
                realization,
                phase_probe,
                bool(degree),
                family == "log_derivative" and bool(degree),
            )
            profile = candidate["profile"]
            candidate["profile"] = profile.xreplace({phase_probe: phase})
            if (
                realization.interval == "sech"
                and candidate["verification"]["status"] == "verified"
            ):
                restored = candidate["profile"]
                jets = {
                    jet: restored.diff(*zip(equation.coordinates, orders, strict=True))
                    for jet, orders in equation.jets.items()
                }
                original = equation.expression.subs(values, simultaneous=True).xreplace(
                    jets
                )
                bounded(original)
                direct = sp.cancel(original.rewrite(sp.exp))
                proof = candidate["verification"]
                proof["direct_residual"] = direct
                if direct != 0:
                    proof.update(
                        status="inconclusive",
                        residual=direct,
                        reason="explicit profile residual not proved zero",
                    )
            if candidate["auxiliary_profile"] is not None:
                candidate["auxiliary_profile"] = candidate[
                    "auxiliary_profile"
                ].xreplace({phase_probe: phase})
            candidate["coordinate_exclusions"] = tuple(
                expression.xreplace({phase_probe: phase})
                for expression in candidate["coordinate_exclusions"]
            )
            if "canonical_profile" in candidate:
                candidate["canonical_profile"] = candidate[
                    "canonical_profile"
                ].xreplace({phase_probe: phase})
            if (
                candidate["verification"]["reason"]
                != "incompatible or undefined branch"
            ):
                candidates.append(candidate)
            else:
                algebra.failure("inconsistent", candidate["verification"]["reason"])
    inconsistent = sum(
        item["count"] for item in algebra.failures if item["status"] == "inconsistent"
    )
    unresolved = sum(
        item["count"] for item in algebra.failures if item["status"] == "inconclusive"
    )
    leading_contradiction = (
        _leading_contradiction(terms, leading[0])
        if degree and len(leading) == 1 and not candidates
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
        "defining_relation": auxiliary.relation,
        "auxiliary_conditions": conditions_unique(
            auxiliary_conditions, auxiliary.conditions
        ),
        "velocity_derivative": auxiliary.rhs.diff(Q) / 2
        if len(auxiliary.variables) == 2
        else None,
        "degree": degree,
        "family": family,
        "basis": [
            {"monomial": monomial, "weight": weight} for monomial, weight in basis
        ],
        "ansatz": ansatz,
        "leading_condition": leading_condition,
        "leading_contradiction": leading_contradiction,
        "ansatz_derivative_steps": [
            {"order": order, "value": value}
            for order, value in enumerate(derivatives[1:], 1)
            if sp.count_ops(value) <= MAX_REPORTED_STEP_OPERATIONS
        ],
        "ansatz_derivative_count": len(derivatives) - 1,
        "coefficient_system": tuple(value for _, value in terms),
        "coefficient_terms": [
            {"monomial": monomial, "value": value} for monomial, value in terms
        ],
        "candidates": candidates,
        "branch_failures": algebra.failures,
        "inconsistent_branches": inconsistent,
        "unresolved_branches": unresolved,
    }
