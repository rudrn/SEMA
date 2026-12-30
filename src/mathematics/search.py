from dataclasses import replace
from time import monotonic

import sympy as sp

from .algebraic_solver import Branch, EliminationStep, OperationTimer, solve
from .conditions import denominators, normalize_constraints
from .equation import Conditions, Equation, UnsupportedMath, conditions_unique
from .profile_expression import compile_profile
from .profiling import Profile as Timings
from .reduction import bounded, first_integral, reduce
from .simplest_equations import AuxiliaryEquation, Q, V
from .simplest_equations.base import Profile
from .simplest_equations.elliptic import (
    JacobiNormal,
    JacobiSN,
    WeierstrassP,
    WeierstrassPPrime,
)
from .simplest_equations.root import RootAuxiliary
from .solution_identity import solution_identity
from .verification import verify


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
    auxiliary_parameter_names: frozenset[str],
    extend_domain: bool = False,
    divisors: tuple[sp.Expr, ...] = (),
) -> dict:
    realization_conditions = realization.conditions
    if (
        realization.initial_value is not None
        and realization.initial_velocity is not None
    ):
        initial = {
            Q: realization.proof_initial_value
            if realization.proof_initial_value is not None
            else realization.initial_value,
            V: realization.initial_velocity,
        }
        denominator = polynomial.as_numer_denom()[1]
        if denominator.has(Q):
            realization_conditions = conditions_unique(
                realization_conditions, (sp.Ne(denominator.xreplace(initial), 0),)
            )
        realization_conditions = conditions_unique(
            realization_conditions,
            tuple(sp.Ne(d.xreplace(initial), 0) for d in divisors),
        )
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
        realized[V] = auxiliary.realized_velocity(realization.q, phase_probe)
    profile = polynomial.xreplace(realized)
    exclusions = (
        *realization.exclusions,
        *(d.xreplace(realized) for d in divisors if d.has(Q)),
    )
    denominator = polynomial.as_numer_denom()[1]
    if requires_q:
        # The Q=0 restriction is recorded separately below.
        denominator = denominator / Q ** denominator.as_powers_dict().get(Q, 0)
    if denominator.has(Q):
        exclusions = (*exclusions, denominator.xreplace(realized))
    # The polynomial normal form was independently substituted into the
    # original equation. If its Q denominator disappeared, derivatives exist
    # through zeros of every regular, explicit auxiliary realization.
    removable_q = (
        extend_domain
        and requires_q
        and verification.status == "verified"
        and realization.implicit_polynomial is None
        and not polynomial.as_numer_denom()[1].has(Q)
    )
    if requires_q and not removable_q:
        numerator = sp.together(realization.q).as_numer_denom()[0]
        if numerator.is_zero is not False:
            exclusions = (*exclusions, numerator)
    steps = [
        {"kind": step.kind, "equation": step.equation, "relations": step.relations}
        for step in branch.steps
    ]
    parameter_relations = [
        sp.Eq(parameter, values[parameter], evaluate=False)
        for parameter in equation.parameters.values()
        if parameter in values
    ]
    fixed_parameters = {
        item.lhs: item.rhs
        for item in equation.conditions
        if isinstance(item, sp.Equality) and item.lhs.is_Symbol and item.rhs.is_number
    }
    specialized_parameters = {
        item.lhs
        for item in (*parameter_relations, *verification.conditions)
        if isinstance(item, sp.Equality)
        and item.lhs in equation.expression.free_symbols
        and item.rhs == 0
    }
    normalized = normalize_constraints(verification.conditions)
    interval = realization.interval
    elliptic_poles = profile.atoms(WeierstrassP)
    has_elliptic_pole = (
        len(elliptic_poles) == 1
        and not profile.has(WeierstrassPPrime)
        and profile.is_polynomial(*elliptic_poles)
    )
    classifications = [
        "degenerate_pde"
        if specialized_parameters
        else "restricted_parameter_family"
        if parameter_relations
        or any(isinstance(item, sp.Equality) for item in normalized)
        else "generic_parameter_family",
        "constant"
        if not nonconstant
        else "singular"
        if exclusions or has_elliptic_pole
        else "local"
        if interval in {"quartic", "weierstrass"}
        else "smooth",
    ]
    if (
        realization.q.has(sp.sin, sp.cos, sp.tan, JacobiSN, JacobiNormal, WeierstrassP)
        or getattr(auxiliary, "modulus", None) is not None
        and not realization.q.has(sp.tanh, sp.coth)
    ):
        classifications.append("periodic")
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
        "parameter_relations": parameter_relations,
        "parameters": {
            "fixed": sorted(fixed_parameters, key=sp.default_sort_key),
            "solved": [item.lhs for item in parameter_relations],
            "free": [
                parameter
                for parameter in equation.parameters.values()
                if parameter not in values
                and parameter not in fixed_parameters
                and parameter not in specialized_parameters
            ],
            "specialized": sorted(specialized_parameters, key=sp.default_sort_key),
        },
        "classification": classifications,
        "domain": "real coordinates and real parameters satisfying the listed conditions",
        "coordinate_exclusions": tuple(dict.fromkeys(exclusions)),
        "interval": realization.interval,
        "implicit_auxiliary": {
            "polynomial": realization.implicit_polynomial,
            "initial_value": realization.initial_value,
            "initial_velocity": realization.initial_velocity,
            "positive_branch": isinstance(auxiliary, RootAuxiliary),
        }
        if realization.implicit_polynomial is not None
        else None,
        "verification": {
            "status": verification.status,
            "residual": verification.residual,
            "substituted_residual": verification.substituted_residual,
            "original_residual": verification.original_residual,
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
            "normalized_conditions": normalized,
            "original_equation": equation.expression,
            **(
                {
                    "domain_extension": "canceled auxiliary denominator; original residual verified on the regular polynomial profile"
                }
                if removable_q
                else {}
            ),
            "parameter_substitutions": parameter_relations,
            "auxiliary_relation": auxiliary.relation,
            "method": auxiliary.id + "_chain_rule",
            "reason": verification.reason,
        },
    }
    if auxiliary_parameter_names:
        result["auxiliary_parameter_relations"] = [
            item
            for item in parameter_relations
            if item.lhs.name in auxiliary_parameter_names
        ]
        result["parameter_relations"] = [
            item
            for item in parameter_relations
            if item.lhs.name not in auxiliary_parameter_names
        ]
    return result


def phase_quadrature(realization: Profile) -> dict:
    """Local inverse on H>0 via F=sinh(t), F_t²=1+F² (Kudryashov 2022)."""
    t = sp.Dummy("t", real=True)
    h = realization.implicit_polynomial
    q0 = realization.initial_value
    v0 = realization.initial_velocity
    f = sp.sinh(t)
    speed_squared = h.xreplace({Q: f}) / (1 + f**2)
    if (
        sp.trigsimp(f.diff(t) ** 2 - (1 + f**2)) != 0
        or sp.simplify(v0**2 - h.xreplace({Q: q0})) != 0
    ):
        raise UnsupportedMath("quadrature compatibility not established")
    return {
        "factor": 1 + Q**2,
        "orientation": -1 if v0.could_extract_minus_sign() else 1,
        "phase_speed_squared": speed_squared,
        "parameter": t,
    }


def solve_ansatz(
    equation: Equation,
    auxiliary: AuxiliaryEquation,
    degree: int,
    solve_for: list[str],
    family: str = "polynomial",
    auxiliary_conditions: Conditions = (),
    integrate_profile: bool = False,
    *,
    expression: dict | str | int | None = None,
    profile_power: int = 1,
    denominator_degree: int = 0,
    elements: tuple[tuple[int, int, int], ...] = (),
    exact_weight: bool = True,
    operation: str = "solve",
    elimination: str = "default",
    auxiliary_parameter_names: frozenset[str] = frozenset(),
    require_integral: bool = False,
    timings: Timings | None = None,
    branch_seconds: float | None = None,
    operation_timer: OperationTimer | None = None,
    verification_deadline: float | None = None,
    extend_domain: bool = False,
    prepared: sp.Tuple | None = None,
    unresolved_systems: sp.Tuple | None = None,
) -> dict:
    timings = timings or Timings()
    custom = None
    if expression is not None:
        try:
            custom = compile_profile(expression, auxiliary)
        except UnsupportedMath as error:
            return {"status": "unsupported", "reason": str(error)}
        if custom.weight > degree or (exact_weight and custom.weight != degree):
            return {
                "status": "unsupported",
                "reason": f"computed expression weight {custom.weight} does not match degree {degree}",
            }
        auxiliary_conditions = conditions_unique(
            auxiliary_conditions, custom.conditions
        )
    raw_basis = (
        ((custom.profile, custom.weight),)
        if custom
        else auxiliary.custom_basis(elements)
        if elements
        else auxiliary.basis(degree, family)
    )
    if any(weight > degree for _, weight in raw_basis):
        return {
            "status": "unsupported",
            "reason": "basis exceeds requested pole weight",
        }
    requires_q = custom is None and any(
        term.as_numer_denom()[1].has(Q) for term, _ in raw_basis
    )
    requires_q |= any(power < 0 or log for power, _, log in elements)
    # Preserve the original domain of the legacy logarithmic and Laurent families.
    requires_q |= (
        not elements
        and family in {"log_derivative", "laurent", "mixed"}
        and bool(degree)
    )
    basis = (
        auxiliary.independent_basis(raw_basis)
        if elements or family == "mixed"
        else raw_basis
    )
    if not basis or (exact_weight and basis[-1][1] != degree):
        return {
            "status": "unsupported",
            "reason": "no basis monomial at this pole weight",
        }
    coefficients = tuple(sp.Dummy(f"a{i}", real=True) for i in range(len(basis)))
    ansatz = sum(
        value * monomial
        for value, (monomial, _) in zip(coefficients, basis, strict=True)
    )
    if custom:
        ansatz = custom.profile
        coefficients = custom.coefficients
        basis = ()
        exact_weight = False
    if auxiliary.id == "energy":
        # Direct quadrature uses the identity map, with no amplitude gauge.
        ansatz = Q
        coefficients = ()
        basis = ((Q, 1),)
        exact_weight = False
    if denominator_degree:
        denominator_coefficients = tuple(
            sp.Dummy(f"b{i}", real=True) for i in range(1, denominator_degree + 1)
        )
        ansatz /= 1 + sum(b * Q**i for i, b in enumerate(denominator_coefficients, 1))
        coefficients += denominator_coefficients
    ansatz = ansatz**profile_power
    leading = (
        ()
        if auxiliary.id == "energy"
        else tuple(
            value
            for value, (_, weight) in zip(
                coefficients[: len(basis)], basis, strict=True
            )
            if weight == degree
        )
    )
    leading_condition = (
        sp.Or(*(sp.Ne(value, 0) for value in leading))
        if degree and exact_weight
        else None
    )
    evidence = {
        **(
            {"expression_weight": custom.weight, "profile_divisors": custom.divisors}
            if custom
            else {}
        ),
        "auxiliary": auxiliary.id,
        "auxiliary_relation": auxiliary.rhs,
        "defining_relation": auxiliary.relation,
        "auxiliary_conditions": conditions_unique(
            auxiliary_conditions, auxiliary.conditions
        ),
        "velocity_derivative": auxiliary.velocity_derivative
        if len(auxiliary.variables) == 2
        else None,
        "degree": degree,
        "family": family,
        "basis": [
            {"monomial": monomial, "weight": weight} for monomial, weight in basis
        ],
        "ansatz": ansatz,
        "leading_condition": leading_condition,
        "requires_nonzero_q": requires_q,
    }
    if operation == "inspect":
        return {"status": "inspected", **evidence}
    residual, jets = reduce(equation)
    integral = first_integral(residual, jets) if integrate_profile and degree else None
    if integral is None and require_integral:
        return {
            "status": "unsupported",
            "reason": "no polynomial first integral established",
            **evidence,
        }
    integration = None
    if integral is not None:
        name = "Cint"
        while name in equation.parameters or name in {
            symbol.name for symbol in equation.coordinates
        }:
            name += "_i"
        constant = sp.Symbol(name, real=True)
        residual = integral - constant
        integration = {"constant": constant, "equation": residual}
        equation = replace(equation, parameters={**equation.parameters, name: constant})
        solve_for = [*solve_for, name]
    anchors = {item.name: item for item in (Q, V, *coefficients)}

    def bindings(packet: sp.Tuple) -> dict:
        return {
            dummy: anchors[dummy.name]
            for dummy in packet.atoms(sp.Dummy)
            if dummy.name in anchors
        }

    if prepared is not None:
        derivatives, terms, conditions = prepared.xreplace(bindings(prepared))
        derivatives = list(derivatives)
        terms = tuple(tuple(item) for item in terms)
        conditions = tuple(conditions)
    else:
        with timings.measure("derivatives"):
            derivatives = [auxiliary.normal_form(ansatz)]
            for _ in jets[1:]:
                derivatives.append(auxiliary.derivative(derivatives[-1]))
                bounded(derivatives[-1])
        substituted = residual.xreplace(dict(zip(jets, derivatives, strict=True)))
        bounded(substituted)
        with timings.measure("coefficient_system"):
            terms = auxiliary.coefficient_terms(substituted, timings=timings)
        conditions = conditions_unique(
            equation.conditions,
            auxiliary_conditions,
            auxiliary.conditions,
            tuple(guard for guard in denominators(substituted) if not guard.has(Q)),
        )
        if degree:
            scales = [
                equation.profile_phase().diff(coordinate)
                for coordinate in equation.coordinates
            ]
            conditions = conditions_unique(
                conditions,
                (sp.Or(*(sp.Ne(value, 0) for value in scales)),),
                (leading_condition,) if leading_condition is not None else (),
            )
    unknowns = (*coefficients, *(equation.parameters[name] for name in solve_for))
    evidence["unknowns"] = unknowns
    evidence["ansatz_conditions"] = conditions
    substituted = residual.xreplace(dict(zip(jets, derivatives, strict=True)))
    if sp.count_ops(substituted) <= 180:
        evidence["substituted_profile_residual"] = substituted
    if elimination == "reverse":
        unknowns = unknowns[::-1]
    system = tuple(value for _, value in terms)
    if operation == "coefficients":
        return {
            "prepared": sp.Tuple(
                sp.Tuple(*derivatives),
                sp.Tuple(*(sp.Tuple(*term) for term in terms)),
                sp.Tuple(*conditions),
            ),
            "status": "constructed",
            **evidence,
            "coefficient_system": system,
            "unknowns": unknowns,
            "conditions": conditions,
            "first_integral": integration,
        }
    remaining = []
    if unresolved_systems is not None:
        unresolved_systems = unresolved_systems.xreplace(bindings(unresolved_systems))
        for equations, variables, guards, relations, *trace in unresolved_systems:
            remaining.append(
                Branch(
                    tuple(equations),
                    tuple(value for value in unknowns if value in variables),
                    tuple(guards),
                    {item.lhs: item.rhs for item in relations},
                    tuple(
                        EliminationStep(
                            kind.name,
                            equation[0] if equation else None,
                            tuple(restrictions),
                        )
                        for kind, equation, restrictions in (trace[0] if trace else ())
                    ),
                )
            )
    algebra = solve(
        system,
        unknowns,
        conditions,
        prefer_groebner=elimination == "groebner_first",
        profile=timings,
        branch_seconds=branch_seconds,
        operation_timer=operation_timer,
        remaining=tuple(remaining),
    )
    candidates = []
    occupied_names = frozenset(
        (*equation.parameters, *(item.name for item in equation.coordinates))
    )
    for branch_index, branch in enumerate(algebra.branches, 1):
        if verification_deadline is not None and monotonic() >= verification_deadline:
            for pending in algebra.branches[branch_index - 1 :]:
                algebra.preserve(pending, "verification time allowance reached")
            break
        values = _simplify_numeric_values(branch.values)
        specialized = replace(
            auxiliary,
            rhs=auxiliary.rhs.subs(values, simultaneous=True),
            velocity=auxiliary.velocity.subs(values, simultaneous=True)
            if auxiliary.velocity is not None
            else None,
        )
        raw = ansatz.subs(values, simultaneous=True)
        if raw.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            algebra.preserve(branch, "undefined transformed profile")
            continue
        polynomial = specialized.normal_form(raw)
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
            if specialized.rhs.is_zero is True or (
                len(specialized.variables) == 2
                and specialized.rhs.is_nonpositive is True
            ):
                algebra.failure("inconsistent", "no real nonconstant auxiliary profile")
            else:
                algebra.preserve(
                    branch, "no supported auxiliary realization established"
                )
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
            with timings.measure("verification"):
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
                    requires_q,
                    auxiliary_parameter_names,
                    extend_domain,
                    tuple(d.subs(values, simultaneous=True) for d in custom.divisors)
                    if custom
                    else (),
                )
            if auxiliary.id == "energy" and realization.implicit_polynomial is not None:
                candidate["quadrature"] = phase_quadrature(realization)
            if integration is not None:
                # The constant is determined by the primitive along the profile.
                # The original equation has no such parameter.
                constant = integration["constant"]
                candidate["integration_constant_relations"] = [
                    item
                    for item in candidate["parameter_relations"]
                    if item.lhs == constant
                ]
            if candidate["verification"]["status"] == "verified":
                candidate["solution_identity"] = solution_identity(
                    candidate, phase_probe, phase, auxiliary.id
                )
            profile = candidate["profile"]
            candidate["algebraic_branch"] = branch_index
            xi = sp.Dummy("xi", real=True)
            candidate["phase_profile"] = profile.xreplace(
                {phase_probe: xi + equation.shift}
            )
            candidate["phase_definition"] = equation.profile_phase() - equation.shift
            candidate["phase_auxiliary_profile"] = (
                candidate["auxiliary_profile"].xreplace(
                    {phase_probe: xi + equation.shift}
                )
                if candidate["auxiliary_profile"] is not None
                else None
            )
            candidate["phase_symbol"] = xi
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
            candidate["phase_exclusions"] = tuple(
                expression.xreplace({phase_probe: xi + equation.shift})
                for expression in candidate["coordinate_exclusions"]
            )
            candidate["coordinate_exclusions"] = tuple(
                expression.xreplace({phase_probe: phase})
                for expression in candidate["coordinate_exclusions"]
            )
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
        item["count"]
        for item in algebra.failures
        if item["status"] in {"unresolved", "inconclusive"}
    ) + sum(
        candidate["verification"]["status"] == "inconclusive"
        for candidate in candidates
    )
    leading_contradiction = (
        _leading_contradiction(terms, leading[0])
        if leading_condition is not None and len(leading) == 1 and not candidates
        else None
    )
    return {
        **evidence,
        "status": "verified"
        if any(c["verification"]["status"] == "verified" for c in candidates)
        else "inconclusive"
        if unresolved
        else "inconsistent",
        "leading_contradiction": leading_contradiction,
        "ansatz_derivative_steps": [
            {"order": order, "value": value}
            for order, value in enumerate(derivatives[1:], 1)
        ],
        "ansatz_derivative_count": len(derivatives) - 1,
        "coefficient_system": tuple(value for _, value in terms),
        "reused_coefficient_system": prepared is not None,
        "resumed_algebraic_branches": len(remaining),
        "first_integral": integration,
        "coefficient_terms": [
            {"monomial": monomial, "value": value} for monomial, value in terms
        ],
        "candidates": candidates,
        "branch_failures": algebra.failures,
        "unresolved_systems": algebra.unresolved,
        "algebraic_completeness": "unresolved"
        if unresolved
        else "resolved_within_tested_system",
        "inconsistent_branches": inconsistent,
        "unresolved_branches": unresolved,
    }
