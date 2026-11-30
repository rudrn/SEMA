import json
from fractions import Fraction

from pydantic import ValidationError

from sema.agent.state import ResearchState, fingerprint
from sema.application.contracts import EquationSpec, ResearchRequest
from sema.application.process import MathExecutor
from sema.application.trial import FixedCoefficient, SolveArgs, SymbolicCoefficient
from sema.config import Limits
from sema.mathematics.simplest_equations import (
    COEFFICIENTS,
    REGISTRY,
    equivalent_family,
)

from .registry import (
    TOOLS,
    BalanceArgs,
    EquivalenceArgs,
    HypothesesArgs,
    ProposeArgs,
    VerifyArgs,
)


class BudgetExhausted(Exception):
    """A run cannot spend another unit of its current budget."""


def trial_group(trial: SolveArgs) -> str:
    if trial.root_degree:
        return "power_substitution"
    if trial.integrate:
        return "first_integral"
    if trial.coefficients:
        return f"parametric_{trial.auxiliary}"
    if trial.jacobi_form:
        return "jacobi_forms"
    return trial.family if trial.family in {"mixed", "laurent"} else "base"


class ToolExecutor:
    def __init__(
        self,
        request: ResearchRequest,
        limits: Limits,
        state: ResearchState,
        math: MathExecutor,
    ) -> None:
        self.request = request
        self.limits = limits
        self.state = state
        self.math = math
        self.equation = request.equation.model_dump(mode="json", exclude={"name"})
        self.auxiliary_parameters = request.auxiliary_parameters.scalars()
        self.selected_wave: dict | None = None
        self.inspected_trials: set[str] = set()

    @property
    def needs_reduction(self) -> bool:
        return (
            self.equation["kind"] == "pde" and self.equation["traveling_wave"] is None
        )

    def catalog(self) -> list[dict]:
        names = self.request.auxiliary_equations
        families = self.request.ansatz_families
        if self.request.expand_auxiliary_search:
            names = list(dict.fromkeys([*names, *REGISTRY]))
            families = list(
                dict.fromkeys(
                    [
                        *families,
                        "polynomial",
                        "log_derivative",
                        "mixed",
                        "laurent",
                        "elliptic_derivative",
                    ]
                )
            )
        return [
            {
                "id": name,
                "pole_order": REGISTRY[name].pole_order,
                "velocity_weight": REGISTRY[name].velocity_weight,
                "configurable_coefficients": COEFFICIENTS[name],
                "parameters": {
                    key: value[:120]
                    for key, value in self.auxiliary_parameters.get(name, {}).items()
                },
                "parameter_previews": any(
                    len(value) > 120
                    for value in self.auxiliary_parameters.get(name, {}).values()
                ),
                "weights": {
                    family: [
                        degree
                        for degree in range(1, self.limits.max_degree + 1)
                        if REGISTRY[name].basis(degree, family)[-1][1] == degree
                    ]
                    for family in families
                },
            }
            for name in names
        ]

    def admissible_trials(self) -> list[SolveArgs]:
        trials: dict[tuple[str, str, int], SolveArgs] = {}
        for catalog in self.catalog():
            auxiliary = catalog["id"]
            for family, weights in catalog["weights"].items():
                canonical = equivalent_family(auxiliary, family)
                for weight in weights:
                    key = auxiliary, canonical, weight
                    if key not in trials or family == "polynomial":
                        trials[key] = SolveArgs(
                            auxiliary=auxiliary, family=family, degree=weight
                        )
        planned = list(trials.values())
        if self.request.expand_auxiliary_search:
            orders = set(self.state.analysis.get("pole_orders", []))
            fractional_weights = {
                Fraction(item["pole_order"]["text"]).numerator
                for item in self.state.analysis.get("fractional_pole_orders", [])
            }
            jacobi_parameters = self.auxiliary_parameters.get("jacobi", {})
            jacobi_forms = (
                ("sn", "cn", "dn") if "p0" in jacobi_parameters else ("cn", "dn")
            )
            for trial in trials.values():
                if trial.family not in {"polynomial", "mixed"} or trial.degree not in (
                    orders | fractional_weights
                    or {REGISTRY[trial.auxiliary].pole_order}
                ):
                    continue
                if trial.family == "polynomial" and self.state.analysis.get(
                    "first_integral_available"
                ):
                    planned.append(trial.model_copy(update={"integrate": True}))
                if trial.auxiliary == "jacobi" and trial.family == "polynomial":
                    planned.extend(
                        trial.model_copy(update={"jacobi_form": form})
                        for form in jacobi_forms
                    )
                if trial.auxiliary == "jacobi" and "p0" in jacobi_parameters:
                    trial = trial.model_copy(update={"jacobi_form": "sn"})
                if proposal := self._parametric_trials(trial):
                    planned.extend(proposal)
            for balance in self.state.analysis.get("fractional_pole_orders", []):
                order = Fraction(balance["pole_order"]["text"])
                if order.denominator > 4 or order.numerator > self.limits.max_degree:
                    continue
                for trial in tuple(planned):
                    if (
                        trial.family == "polynomial"
                        and trial.degree == order.numerator
                        and trial.degree % REGISTRY[trial.auxiliary].pole_order == 0
                    ):
                        planned.append(
                            trial.model_copy(update={"root_degree": order.denominator})
                        )
        return list({self.trial_key(trial): trial for trial in planned}.values())

    def _parametric_trials(self, trial: SolveArgs) -> list[SolveArgs]:
        keys = COEFFICIENTS[trial.auxiliary]
        configured = self.auxiliary_parameters.get(trial.auxiliary, {})
        unknown = SymbolicCoefficient(mode="solve")
        general = {key: unknown for key in keys if key not in configured}
        proposals = []
        if trial.auxiliary in {"cubic", "quartic"} and not configured:
            # Sweep sparse polynomial laws before attempting the dense system.
            # Normalize only this subset; the dense trial retains all coefficients.
            leading = 4 if trial.auxiliary == "cubic" else 1
            for key in keys[:-1]:
                sparse = {
                    name: FixedCoefficient(mode="fixed", value=0) for name in keys
                }
                sparse[keys[-1]] = FixedCoefficient(mode="fixed", value=leading)
                proposals.append(
                    trial.model_copy(update={"coefficients": {**sparse, key: unknown}})
                )
        if general:
            proposals.append(trial.model_copy(update={"coefficients": general}))
        return proposals

    @staticmethod
    def trial_options(trial: SolveArgs) -> dict:
        options = trial.model_dump(exclude_defaults=True)
        return {
            key: sorted(
                value,
                key=lambda item: (
                    item.get("q", 0),
                    item.get("velocity", 0),
                    item.get("log_derivative", 0),
                ),
            )
            if key == "basis"
            else value
            for key, value in options.items()
            if key
            in {
                "coefficients",
                "basis",
                "exact_weight",
                "elimination",
                "root_degree",
                "integrate",
                "jacobi_form",
            }
            and value
            or key == "exact_weight"
        }

    @classmethod
    def trial_key(cls, trial: SolveArgs) -> str:
        return fingerprint(
            [
                trial.auxiliary,
                equivalent_family(trial.auxiliary, trial.family),
                trial.degree,
                cls.trial_options(trial),
            ]
        )[:24]

    def pending_trials(self) -> list[dict]:
        attempted = {trial["trial_key"] for trial in self.state.hypotheses.values()}
        return [
            trial
            for trial in self.state.analysis.get("admissible_hypotheses", [])
            if trial["trial_key"] not in attempted
        ]

    async def analyze(self) -> None:
        payload = {"action": "analyze", "equation": self.equation}
        if self.selected_wave:
            payload["phase_origin"] = self.selected_wave["origin"]
        self.state.analysis = await self.math(payload, self.limits.tool_seconds)
        if self.selected_wave:
            self.state.analysis.update(
                phase_origin=self.selected_wave["origin"],
                selected_wave=self.selected_wave,
            )
        data = self.state.analysis
        data["admissible_hypotheses"] = (
            [
                {
                    "auxiliary": trial.auxiliary,
                    "family": trial.family,
                    "weight": trial.degree,
                    "trial_key": self.trial_key(trial),
                    "group": trial_group(trial),
                    "status": "pending",
                    **self.trial_options(trial),
                }
                for trial in self.admissible_trials()
            ]
            if "nonconstant" in self.request.target_solution_types
            else []
        )
        await self.state.event(
            "equation_analyzed",
            status=data["status"],
            degrees=data.get("logistic_degrees", []),
        )

    async def _error(self, name: str, code: str) -> dict:
        await self.state.event("tool_error", name=name, code=code)
        return {"status": "error", "code": code}

    async def dispatch(
        self, name: str, arguments: str, *, phase_origin: str | None = None
    ) -> dict:
        if (
            self.limits.tool_calls is not None
            and self.state.tool_calls >= self.limits.tool_calls
        ):
            raise BudgetExhausted("tool_calls")
        self.state.tool_calls += 1
        if name not in TOOLS:
            return await self._error(name, "unknown_tool")
        try:
            if len(arguments) > 2048:
                return await self._error(name, "invalid_arguments")
            args = TOOLS[name][0].model_validate(json.loads(arguments))
        except (ValueError, ValidationError, RecursionError):
            return await self._error(name, "invalid_arguments")
        await self.state.event("tool_called", name=name, arguments=args.model_dump())
        data = self.state.analysis
        match name, args:
            case "select_traveling_wave", _:
                return await self._select_wave(phase_origin or self.request.mode)
            case "analyze_equation", _:
                return {
                    "status": data["status"],
                    "phase_origin": data.get("phase_origin"),
                    "order": data.get("order"),
                    "reduced_equation": data.get("reduced_equation", {}).get(
                        "text", ""
                    )[:600],
                    "diagnostic": data.get("diagnostic") or data.get("reason"),
                }
            case "find_dominant_balance", BalanceArgs(offset=offset):
                balances = data.get("balances", [])
                return {
                    "status": data["status"],
                    "offset": offset,
                    "next_offset": offset + 6 if offset + 6 < len(balances) else None,
                    "degrees": data.get("logistic_degrees", []),
                    "pole_orders": data.get(
                        "pole_orders", data.get("logistic_degrees", [])
                    ),
                    "balances": [
                        {
                            "status": balance.get("status"),
                            "pole_order": balance["pole_order"]["text"],
                            "amplitude": (balance["amplitude"] or {}).get("text"),
                            "conditions": [
                                condition["text"][:120]
                                for condition in balance["conditions"][:4]
                            ],
                        }
                        for balance in balances[offset : offset + 6]
                    ],
                    "excluded_count": len(data.get("excluded_balances", [])),
                }
            case "list_simplest_equations", _:
                return {
                    "status": "ok",
                    "equations": self.catalog(),
                }
            case "list_hypotheses", HypothesesArgs(id=identity, offset=offset) if (
                identity
            ):
                hypothesis = self.state.hypotheses.get(identity)
                if hypothesis is None:
                    return await self._error(name, "unknown_hypothesis")
                result = hypothesis.get("result", {})
                systems = [
                    system
                    for component in result.get("components", [result])
                    for system in component.get("unresolved_systems", [])
                ]
                if offset == 0 or offset < len(systems):
                    self.inspected_trials.add(f"unresolved:{identity}:{offset}")
                return {
                    "status": "ok",
                    "trial": hypothesis["trial_key"],
                    "branch_status": hypothesis.get("branch_status", "pending"),
                    "unresolved_count": len(systems),
                    "next_offset": offset + 2 if offset + 2 < len(systems) else None,
                    "unresolved_systems": [
                        {
                            "reason": item["reason"],
                            "equation_count": len(item["equations"]),
                            **{
                                field: [expr["text"][:120] for expr in item[field][:4]]
                                for field in (
                                    "equations",
                                    "unknowns",
                                    "conditions",
                                    "relations",
                                )
                            },
                        }
                        for item in systems[offset : offset + 2]
                    ],
                }
            case "list_hypotheses", HypothesesArgs(offset=offset):
                return {
                    "status": "ok",
                    "pending_count": len(pending := self.pending_trials()),
                    "pending": pending[offset : offset + 12],
                    "next_offset": offset + 12 if offset + 12 < len(pending) else None,
                    "hypotheses": [
                        {
                            "id": item["id"],
                            "degree": item["degree"],
                            "auxiliary": item["auxiliary"],
                            "family": item.get("family", "polynomial"),
                            "status": item.get("branch_status", "pending"),
                        }
                        for item in self.state.hypotheses.values()
                    ],
                }
            case "compare_solutions", EquivalenceArgs(left=left, right=right):
                if (
                    left.id not in self.state.solutions
                    or right.id not in self.state.solutions
                ):
                    return await self._error(name, "verified_candidates_required")
                return await self._compare(left.id, right.id)
            case "verify_solution", VerifyArgs() as arguments:
                identity = arguments.resolved_id
                if (
                    identity in self.state.hypotheses
                    and identity not in self.state.candidates
                ):
                    return await self._error(name, "hypothesis_id_is_not_candidate_id")
                if identity not in self.state.candidates:
                    return await self._error(name, "unknown_candidate")
                proof = self.state.candidates[identity]["verification"]
                return {
                    "id": identity,
                    "status": proof["status"],
                    "reason": proof["reason"],
                    "residual": proof["residual"]["text"][:300],
                }
            case "finish_research", _:
                return {
                    "status": "finished",
                    "pending_count": len(self.pending_trials()),
                }
            case "propose_transformation", ProposeArgs() as proposal:
                await self.state.event(
                    "transformation_proposed", **proposal.model_dump()
                )
                return {"status": "recorded", "transformation": proposal.transformation}
            case "solve_with_ansatz", SolveArgs(
                auxiliary=auxiliary, degree=degree, family=family
            ) as trial:
                if degree and self.needs_reduction and trial.operation != "inspect":
                    return await self._error(name, "profile_reduction_required")
                if degree > self.limits.max_degree:
                    return await self._error(name, "degree_exceeds_budget")
                target = "nonconstant" if degree else "constant"
                if target not in self.request.target_solution_types:
                    return await self._error(name, "solution_type_excluded")
                catalog = next(
                    (item for item in self.catalog() if item["id"] == auxiliary), None
                )
                if catalog is None:
                    return await self._error(name, "auxiliary_excluded")
                if family not in catalog["weights"]:
                    return await self._error(name, "ansatz_family_excluded")
                if trial.coefficients.keys() - set(COEFFICIENTS[auxiliary]):
                    return await self._error(name, "unknown_auxiliary_coefficient")
                if trial.jacobi_form is not None and auxiliary != "jacobi":
                    return await self._error(name, "jacobi_form_requires_jacobi")
                if (
                    auxiliary == "jacobi"
                    and trial.coefficients
                    and trial.jacobi_form is None
                    and "p0" in self.auxiliary_parameters.get(auxiliary, {})
                ):
                    return await self._error(name, "incompatible_auxiliary_coefficient")
                if not degree and (
                    trial.basis
                    or trial.coefficients
                    or trial.root_degree
                    or trial.integrate
                    or trial.jacobi_form
                ):
                    return await self._error(name, "constant_has_no_auxiliary")
                if trial.root_degree and (
                    family != "polynomial"
                    or any(item.velocity or item.log_derivative for item in trial.basis)
                ):
                    return await self._error(
                        name, "power_substitution_requires_polynomial"
                    )
                if (
                    degree
                    and trial.exact_weight
                    and not trial.basis
                    and degree not in catalog["weights"][family]
                ):
                    return await self._error(name, "unsupported_ansatz_weight")
                return await self._solve(trial)
        raise RuntimeError("tool registry and dispatcher disagree")

    async def _select_wave(self, origin: str) -> dict:
        name = "select_traveling_wave"
        if not self.needs_reduction:
            return await self._error(
                name, "profile_reduction_already_set_or_not_applicable"
            )
        occupied = {
            self.equation["dependent"],
            *self.equation["independent"],
            *self.equation["parameters"],
        }
        unknowns = []
        for symbol in ("k", "omega"):
            while symbol in occupied:
                symbol += "_"
            unknowns.append(symbol)
        wave = dict(zip(("k", "omega"), unknowns, strict=True))
        try:
            effective = EquationSpec.model_validate(
                {
                    **self.equation,
                    "traveling_wave": wave,
                    "parameters": [*self.equation["parameters"], *unknowns],
                    "solve_for": [*self.equation["solve_for"], *unknowns],
                }
            )
        except ValidationError:
            return await self._error(name, "unsupported_symbolic_phase_parameters")
        self.equation = effective.model_dump(mode="json", exclude={"name"})
        self.selected_wave = {
            "origin": origin,
            "coefficients": wave,
            "unknowns": unknowns,
        }
        await self.state.event("wave_reduction_selected", **self.selected_wave)
        await self.analyze()
        return {
            "status": self.state.analysis["status"],
            "phase": self.state.analysis.get("phase", {}).get("text"),
            "pole_orders": self.state.analysis.get("pole_orders", []),
            "unknowns": unknowns,
        }

    async def _solve(self, trial: SolveArgs) -> dict:
        auxiliary, degree, family = trial.auxiliary, trial.degree, trial.family
        options = self.trial_options(trial)
        hypothesis = {
            "auxiliary": auxiliary,
            "degree": degree,
            "parent_id": None,
            "transformations": [self.selected_wave]
            if degree and self.selected_wave
            else [],
            **options,
        }
        if degree == 0:
            # A scalar constant has no auxiliary phase or domain.
            hypothesis["auxiliary"] = auxiliary = "logistic"
            family = "polynomial"
        identity_family = equivalent_family(auxiliary, family)
        if identity_family != "polynomial":
            hypothesis["family"] = identity_family
        identity = fingerprint(hypothesis)[:24]
        if trial.operation != "solve":
            key = trial.operation + identity
            if key in self.inspected_trials:
                return {"status": "duplicate", "id": identity}
            result = await self.math(
                self._solve_payload(trial), self.limits.tool_seconds
            )
            self.inspected_trials.add(key)
            preview = {
                "status": result["status"],
                "id": identity,
                "components": [
                    {
                        "status": part["status"],
                        "reason": part.get("reason"),
                        "relation": part.get("defining_relation", {}).get("text", "")[
                            :180
                        ],
                        "ansatz": part.get("ansatz", {}).get("text", "")[:350],
                        "basis": [
                            term["monomial"]["text"][:80]
                            for term in part.get("basis", [])
                        ],
                        "equation_count": len(part.get("coefficient_system", [])),
                        "equations": [
                            equation["text"][:140]
                            for equation in part.get("coefficient_system", [])[:6]
                        ],
                    }
                    for part in result.get("components", [result])
                ],
            }
            await self.state.event(
                "hypothesis_previewed", operation=trial.operation, **preview
            )
            return preview
        if identity in self.state.hypotheses:
            await self.state.event("hypothesis_duplicate", id=identity)
            return {"status": "duplicate", "id": identity}
        if family != "polynomial":
            hypothesis["family"] = family
        hypothesis.update(
            id=identity,
            status="running",
            branch_status="pending",
            trial_key=self.trial_key(trial),
            auxiliary_parameters=self.auxiliary_parameters.get(auxiliary, {}),
        )
        self.state.hypotheses[identity] = hypothesis
        await self.state.event(
            "hypothesis_started",
            id=identity,
            auxiliary=auxiliary,
            degree=degree,
            family=family,
        )
        result = await self.math(
            self._solve_payload(
                trial.model_copy(update={"family": family, "auxiliary": auxiliary})
            ),
            self.limits.tool_seconds,
        )
        candidates = self.state.store_candidates(identity, result)
        hypothesis.update(
            status=result["status"],
            branch_status="unresolved"
            if result["status"] in {"inconclusive", "invalid_equation"}
            else result["status"],
            result=result,
            candidates=candidates,
        )
        await self.state.event(
            "hypothesis_finished",
            id=identity,
            status=result["status"],
            candidate_count=len(candidates),
            candidates=candidates[:24],
        )
        return {
            "status": result["status"],
            "id": identity,
            "reference": {"kind": "hypothesis", "id": identity},
            "candidates": candidates[:12],
            "candidate_count": len(candidates),
            "inconsistent_branches": result.get("inconsistent_branches"),
            "unresolved_branches": result.get("unresolved_branches"),
        }

    def _solve_payload(self, trial: SolveArgs) -> dict:
        return {
            "action": "solve",
            "equation": self.equation,
            "auxiliary": trial.auxiliary,
            "degree": trial.degree,
            "family": trial.family,
            "auxiliary_parameters": self.auxiliary_parameters.get(trial.auxiliary, {}),
            "trial": trial.model_dump(exclude_defaults=True),
        }

    async def _compare(self, left: str, right: str) -> dict:
        if left == right:
            return {"status": "equivalent", "method": "canonical_identity"}
        lhs = self.state.solutions[left].get("solution_identity")
        rhs = self.state.solutions[right].get("solution_identity")
        groups = ("conditions", "exclusions", "relations")
        if (
            lhs is None
            or rhs is None
            or lhs["interval"] != rhs["interval"]
            or any(lhs[group] != rhs[group] for group in groups)
        ):
            return {
                "status": "unproved",
                "reason": "validity domains have not been matched",
            }
        conditions = [
            item["ast"] for group in ("conditions", "relations") for item in lhs[group]
        ]
        if (
            not lhs["profile"]["ast"]
            or not rhs["profile"]["ast"]
            or not all(conditions)
        ):
            return {
                "status": "unproved",
                "reason": "unsupported symbolic representation",
            }
        return await self.math(
            {
                "action": "compare",
                "left": lhs["profile"]["ast"],
                "right": rhs["profile"]["ast"],
                "conditions": conditions,
            },
            self.limits.tool_seconds,
        )
