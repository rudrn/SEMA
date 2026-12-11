import json
from fractions import Fraction
from functools import cached_property
from time import monotonic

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

from .hypothesis_identity import affine_transport, canonical_law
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
        self.explicit_auxiliary_parameters = request.auxiliary_parameters.scalars(
            explicit_only=True
        )
        self.selected_wave = state.analysis.get("selected_wave")
        if self.selected_wave:
            self.equation["traveling_wave"] = self.selected_wave["coefficients"]
            self.equation["parameters"].extend(self.selected_wave["unknowns"])
            self.equation["solve_for"].extend(self.selected_wave["unknowns"])
        self._canonical: dict[str, list[dict]] = {}
        self._queue: dict[str, SolveArgs] | None = None
        self.deadline = (
            state.started + limits.run_seconds
            if limits.run_seconds is not None
            else None
        )
        self.inspected_trials: set[str] = set()
        self.coverage_cas_reserve = 0.0

    @property
    def needs_reduction(self) -> bool:
        return (
            self.equation["kind"] == "pde" and self.equation["traveling_wave"] is None
        )

    def catalog(self) -> list[dict]:
        return self._catalog

    @cached_property
    def _catalog(self) -> list[dict]:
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

    @property
    def optimized(self) -> bool:
        return self.request.expand_auxiliary_search or self.request.mode in {
            "baseline",
            "heuristic",
        }

    def canonical_key(self, trial: SolveArgs) -> tuple[str, str]:
        options = self.trial_options(trial)
        if not self.optimized or not trial.degree:
            return self.trial_key(trial), "identical trial"
        configured = self.auxiliary_parameters.get(trial.auxiliary, {})
        family = equivalent_family(trial.auxiliary, trial.family)
        canonical_trial = trial
        if trial.basis and family == "polynomial":
            # Repeated monomials carry a single independent coefficient.
            # Keep lower-weight and denominator semantics unchanged.
            actual = {
                (item.q, item.velocity, item.log_derivative) for item in trial.basis
            }
            basis = REGISTRY[trial.auxiliary].basis(trial.degree, "polynomial")
            if trial.auxiliary in {"riccati", "logistic"} and actual == {
                (weight, 0, 0) for _, weight in basis
            }:
                options.pop("basis", None)
                canonical_trial = trial.model_copy(
                    update={"basis": [], "family": family}
                )
        law, method = canonical_law(
            canonical_trial, configured, rescale_phase=bool(self.selected_wave)
        )
        options.pop("coefficients", None)
        options.pop("jacobi_form", None)
        return fingerprint(
            [
                law,
                family,
                trial.degree,
                options,
            ]
        )[:24], method

    def budget(self) -> dict:
        return {
            "wall_seconds": max(0, self.deadline - monotonic())
            if self.deadline is not None
            else None,
            "cas_seconds": max(
                0, self.limits.cas_seconds - self.state.metrics["cas_seconds"]
            )
            if self.limits.cas_seconds is not None
            else None,
            "tool_seconds": self.limits.tool_seconds,
        }

    async def calculate(self, payload: dict, seconds: float) -> dict:
        remaining = self.budget()
        for name in ("cas_seconds", "wall_seconds"):
            if remaining[name] is not None:
                if remaining[name] <= 0:
                    raise BudgetExhausted(
                        "cas_time" if name == "cas_seconds" else "wall_time"
                    )
                seconds = min(remaining[name], seconds)
        if self.coverage_cas_reserve and remaining["cas_seconds"] is not None:
            share = remaining["cas_seconds"] - self.coverage_cas_reserve
            if share <= 0:
                raise BudgetExhausted("coverage_cas_reserved")
            seconds = min(seconds, share)
        started = monotonic()
        try:
            result = await self.math(payload, seconds)
        finally:
            self.state.metrics["cas_seconds"] += monotonic() - started
        self.state.metrics["timeouts"] += result.get("status") == "timeout"
        totals = self.state.metrics["profiling"]
        for part in result.get("components", [result]):
            for key, duration in part.get("profiling", {}).items():
                totals[key] = totals.get(key, 0.0) + duration
        return result

    def complexity(self, trial: SolveArgs) -> dict:
        entry = REGISTRY[trial.auxiliary]
        terms = len(trial.basis or entry.basis(trial.degree, trial.family))
        unknowns = (
            terms
            + len(self.equation["solve_for"])
            + trial.integrate
            + sum(
                coefficient.mode == "solve"
                for coefficient in trial.coefficients.values()
            )
        )
        order = self.state.analysis.get("order", 1) - trial.integrate
        estimate = max(1, terms * (trial.degree + max(0, order)) + unknowns**2)
        return {"basis_terms": terms, "unknowns": unknowns, "score": estimate}

    def admissible_trials(self) -> list[SolveArgs]:
        if self._queue is not None:
            return list(self._queue.values())
        trials: dict[tuple[str, str, int], SolveArgs] = {}
        for catalog in self.catalog():
            auxiliary = catalog["id"]
            for family, weights in catalog["weights"].items():
                canonical = (
                    family if self.optimized else equivalent_family(auxiliary, family)
                )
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
        self._canonical = {}
        unique = {}
        for trial in planned:
            key, method = self.canonical_key(trial)
            if key in unique:
                previous = unique[key]
                if previous != trial:
                    aliases = self._canonical.setdefault(key, [])
                    alias = self.alias(previous, trial, method)
                    if alias not in aliases:
                        aliases.append(alias)
            else:
                unique[key] = trial
        self._queue = unique
        return list(unique.values())

    def _planned_representative(self, canonical: str) -> SolveArgs | None:
        if self._queue is None:
            self.admissible_trials()
        assert self._queue is not None
        return self._queue.get(canonical)

    def alias(self, source: SolveArgs, target: SolveArgs, method: str) -> dict:
        item = {
            "trial_key": self.trial_key(target),
            "method": method,
            "trial": target.model_dump(exclude_defaults=True),
        }
        if method == "affine Riccati normal form":
            item["parameter_transport"] = affine_transport(
                source, target, self.auxiliary_parameters.get("riccati", {})
            )
        return item

    def _parametric_trials(self, trial: SolveArgs) -> list[SolveArgs]:
        keys = COEFFICIENTS[trial.auxiliary]
        configured = self.explicit_auxiliary_parameters.get(trial.auxiliary, {})
        unknown = SymbolicCoefficient(mode="solve")
        general = {key: unknown for key in keys if key not in configured}
        proposals = (
            [trial.model_copy(update={"coefficients": general})] if general else []
        )
        if len(general) >= 2 and trial.family == "polynomial":
            free = SymbolicCoefficient(mode="free")
            proposals.append(
                trial.model_copy(update={"coefficients": dict.fromkeys(general, free)})
            )
        if trial.auxiliary in {"cubic", "quartic"} and not configured:
            # Retain sparse specializations alongside the joint symbolic system.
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
        attempted = {
            key
            for trial in self.state.hypotheses.values()
            for key in [
                trial["trial_key"],
                *(item["trial_key"] for item in trial.get("aliases", [])),
            ]
        }
        attempted_classes = {
            trial.get("canonical_key") for trial in self.state.hypotheses.values()
        }
        return [
            trial
            for trial in self.state.analysis.get("admissible_hypotheses", [])
            if trial["trial_key"] not in attempted
            and (
                "canonical_key" not in trial
                or trial["canonical_key"] not in attempted_classes
            )
        ]

    async def analyze(self) -> None:
        payload = {"action": "analyze", "equation": self.equation}
        if self.selected_wave:
            payload["phase_origin"] = self.selected_wave["origin"]
        self.state.analysis = await self.calculate(payload, self.limits.tool_seconds)
        self._queue = None
        if self.selected_wave:
            self.state.analysis.update(
                phase_origin=self.selected_wave["origin"],
                selected_wave=self.selected_wave,
            )
        self.prepare_plan()
        await self.state.event(
            "equation_analyzed",
            status=self.state.analysis["status"],
            degrees=self.state.analysis.get("logistic_degrees", []),
        )

    def prepare_plan(self) -> None:
        data = self.state.analysis
        data["admissible_hypotheses"] = (
            [
                {
                    "auxiliary": trial.auxiliary,
                    "family": trial.family,
                    "weight": trial.degree,
                    "trial_key": self.trial_key(trial),
                    **(
                        {"canonical_key": self.canonical_key(trial)[0]}
                        if self.optimized
                        else {}
                    ),
                    "group": trial_group(trial),
                    "status": "pending",
                    **(
                        {"complexity": self.complexity(trial)} if self.optimized else {}
                    ),
                    **(
                        {"aliases": self._canonical[self.canonical_key(trial)[0]]}
                        if self.canonical_key(trial)[0] in self._canonical
                        else {}
                    ),
                    **self.trial_options(trial),
                }
                for trial in self.admissible_trials()
            ]
            if "nonconstant" in self.request.target_solution_types
            else []
        )
        self.state.metrics["catalog_aliases"] = sum(map(len, self._canonical.values()))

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
            case "list_hypotheses", HypothesesArgs(
                prioritize=key, priority=priority, retry=retry
            ) if key:
                trial = next(
                    (
                        trial
                        for trial in self.admissible_trials()
                        if self.trial_key(trial) == key
                    ),
                    None,
                )
                if trial is None:
                    return await self._error(name, "unknown_trial")
                if retry:
                    return await self.retry(trial)
                self.state.priorities[key] = priority
                self.inspected_trials.add(f"priority:{key}")
                await self.state.event(
                    "hypothesis_prioritized", trial_key=key, priority=priority
                )
                return {"status": "ok", "trial": key, "priority": priority}
            case "list_hypotheses", HypothesesArgs(
                id=identity, offset=offset, retry=retry
            ) if identity:
                hypothesis = self.state.hypotheses.get(identity)
                if hypothesis is None:
                    return await self._error(name, "unknown_hypothesis")
                if retry:
                    trial = SolveArgs.model_validate(
                        hypothesis.get("trial")
                        or {
                            **{
                                key: hypothesis[key]
                                for key in SolveArgs.model_fields
                                if key in hypothesis
                            },
                            "operation": "solve",
                        }
                    )
                    return await self.retry(trial, previous=hypothesis)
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
                page = 8 if self.optimized else 12
                return {
                    "status": "ok",
                    "pending_count": len(pending := self.pending_trials()),
                    "pending": pending[offset : offset + page],
                    "budget": self.budget(),
                    "profiling": self.state.metrics["profiling"],
                    "coverage": {
                        "planned": len(data.get("admissible_hypotheses", [])),
                        "pending": len(pending),
                        "attempted": len(self.state.hypotheses),
                    },
                    "next_offset": offset + page
                    if offset + page < len(pending)
                    else None,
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
            case "compare_solutions", EquivalenceArgs(
                left=left, right=right
            ) as comparison:
                if (
                    left.id not in self.state.solutions
                    or right.id not in self.state.solutions
                ):
                    return await self._error(name, "verified_candidates_required")
                relation = await self._compare(left.id, right.id, comparison)
                self.state.relationships.append(
                    {"left": left.id, "right": right.id, **relation}
                )
                await self.state.event(
                    "solution_relation", left=left.id, right=right.id, **relation
                )
                return relation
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

    async def retry(self, trial: SolveArgs, *, previous: dict | None = None) -> dict:
        key = self.trial_key(trial)
        previous = previous or next(
            (
                item
                for item in self.state.hypotheses.values()
                if item["trial_key"] == key
            ),
            None,
        )
        if not previous or (
            previous.get("branch_status")
            not in {
                "timeout",
                "unresolved",
                "interrupted",
                "cancelled",
                "budget_exhausted",
            }
            and not previous.get("result", {}).get("unresolved_branches")
        ):
            return {"status": "error", "code": "retry_requires_unresolved_trial"}
        # Try the same system with another exact elimination order and a higher
        # operation ceiling. Keep the first attempt and its unresolved evidence.
        elimination = "reverse" if trial.elimination != "reverse" else "groebner_first"
        return await self._solve(
            trial.model_copy(update={"elimination": elimination}),
            retry_of=previous["id"],
        )

    async def _solve(self, trial: SolveArgs, *, retry_of: str | None = None) -> dict:
        if (
            self.optimized
            and trial.degree
            and trial.operation != "inspect"
            and retry_of is None
        ):
            canonical, method = self.canonical_key(trial)
            representative = self._planned_representative(canonical)
            if representative is not None:
                representative = representative.model_copy(
                    update={"operation": trial.operation}
                )
                if representative != trial:
                    result = await self._solve(representative)
                    alias = self.alias(representative, trial, method)
                    # A coefficient preview is expressed in the representative
                    # basis, just like the stored proof used by a solve.
                    await self.state.event(
                        "hypothesis_representative_used",
                        id=result["id"],
                        operation=trial.operation,
                        **alias,
                    )
                    return {
                        **result,
                        "representative_trial": representative.model_dump(
                            exclude_defaults=True
                        ),
                        **(
                            {"parameter_transport": alias["parameter_transport"]}
                            if "parameter_transport" in alias
                            else {}
                        ),
                    }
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
            if key in self.state.previews or key in self.inspected_trials:
                self.state.metrics["duplicates_prevented"] += 1
                return self.state.previews.get(
                    key, {"status": "duplicate", "id": identity}
                )
            result = await self.calculate(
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
            if trial.operation == "coefficients":
                packets = [
                    part.get("prepared", {}).get("ast")
                    for part in result.get("components", [result])
                ]
                if any(packets) and len(json.dumps(packets)) <= 128_000:
                    cache_key = "prepared:" + self._coefficient_key(trial)
                    self.state.previews[cache_key] = packets
                    existing = [
                        key
                        for key in self.state.previews
                        if key.startswith("prepared:")
                    ]
                    if len(existing) > 4:
                        self.state.previews.pop(existing[0])
            self.state.previews[key] = preview
            await self.state.event(
                "hypothesis_previewed", operation=trial.operation, **preview
            )
            return preview
        canonical, method = self.canonical_key(trial)
        previous = self.state.hypotheses.get(identity) or next(
            (
                item
                for item in self.state.hypotheses.values()
                if item.get("canonical_key") == canonical
            ),
            None,
        )
        if previous is None and self.optimized and self.state.hypotheses:
            system_key, _ = self.canonical_key(
                trial.model_copy(update={"elimination": "default"})
            )
            previous = next(
                (
                    item
                    for item in self.state.hypotheses.values()
                    if item.get("system_key") == system_key
                    and not item.get("retry_of")
                    and item.get("status") in {"verified", "inconsistent"}
                    and item.get("result", {}).get("algebraic_completeness")
                    == "resolved_within_tested_system"
                ),
                None,
            )
        if previous is not None:
            self.state.metrics["duplicates_prevented"] += 1
            previous_trial = (
                SolveArgs.model_validate(previous["trial"])
                if "trial" in previous
                else trial
            )
            alias = self.alias(previous_trial, trial, method)
            aliases = previous.setdefault("aliases", [])
            if alias not in aliases:
                aliases.append(alias)
            await self.state.event("hypothesis_duplicate", id=previous["id"], **alias)
            if not self.optimized:
                return {"status": "duplicate", "id": previous["id"], "method": method}
            return {
                "status": "duplicate",
                "id": previous["id"],
                "method": method,
                "reused_status": previous["status"],
                "reference": {"kind": "hypothesis", "id": previous["id"]},
                "candidates": previous.get("candidates", [])[:12],
                **(
                    {"parameter_transport": alias["parameter_transport"]}
                    if "parameter_transport" in alias
                    else {}
                ),
            }
        if family != "polynomial":
            hypothesis["family"] = family
        hypothesis.update(
            id=identity,
            status="running",
            branch_status="pending",
            trial_key=self.trial_key(trial),
            canonical_key=canonical,
            system_key=self.canonical_key(
                trial.model_copy(update={"elimination": "default"})
            )[0],
            group=trial_group(trial),
            trial=trial.model_dump(exclude_defaults=True),
            aliases=[],
            **({"retry_of": retry_of} if retry_of else {}),
            auxiliary_parameters=self.auxiliary_parameters.get(auxiliary, {}),
        )
        equivalences = []
        if not retry_of:
            planned = self._planned_representative(canonical)
            if planned is not None:
                members = [
                    planned,
                    *(
                        SolveArgs.model_validate(item["trial"])
                        for item in self._canonical.get(canonical, [])
                    ),
                ]
                equivalences = [
                    self.alias(trial, item, self.canonical_key(item)[1])
                    for item in members
                    if item != trial
                ]
                hypothesis["catalog_equivalences"] = equivalences
        self.state.hypotheses[identity] = hypothesis
        await self.state.event(
            "hypothesis_started",
            id=identity,
            auxiliary=auxiliary,
            degree=degree,
            family=family,
        )
        payload = self._solve_payload(
            trial.model_copy(update={"family": family, "auxiliary": auxiliary})
        )
        prepared = self.state.previews.get("prepared:" + self._coefficient_key(trial))
        if prepared:
            payload["prepared_systems"] = prepared
        if retry_of:
            previous_result = self.state.hypotheses[retry_of].get("result", {})
            components = previous_result.get("components", [previous_result])
            for include_trace in (True, False):
                packets = [
                    self._unresolved_packet(
                        part.get("unresolved_systems", []), include_trace=include_trace
                    )
                    for part in components
                ]
                if any(packets) and len(json.dumps(packets)) <= 128_000:
                    payload["unresolved_systems"] = packets
                    break
        seconds = self.limits.tool_seconds
        if self.optimized and self.request.mode != "baseline":
            estimate = self.complexity(trial)["score"]
            history = [
                item["cas_seconds"]
                for item in self.state.hypotheses.values()
                if item.get("auxiliary") == auxiliary and "cas_seconds" in item
            ]
            expected = sum(history) / len(history) if history else 0
            seconds = min(seconds, max(1.0, 0.16 * estimate, 1.5 * expected))
        if retry_of:
            seconds = self.limits.tool_seconds
        elif self.optimized and self.request.mode != "baseline":
            remaining = self.budget()
            available = min(
                (
                    remaining[key]
                    for key in ("wall_seconds", "cas_seconds")
                    if remaining[key] is not None
                ),
                default=float("inf"),
            )
            pending_auxiliaries = {item["auxiliary"] for item in self.pending_trials()}
            attempted_auxiliaries = {
                item["auxiliary"]
                for item in self.state.hypotheses.values()
                if item["degree"] and item["id"] != identity
            }
            reserve = pending_auxiliaries - attempted_auxiliaries - {auxiliary}
            if reserve:
                seconds = min(seconds, available / (len(reserve) + 1))
            elif sum(item.mode != "fixed" for item in trial.coefficients.values()) >= 2:
                seconds = min(seconds, max(1.5, available / 3))
        hypothesis["operation_seconds"] = seconds
        started = monotonic()
        try:
            result = await self.calculate(payload, seconds)
        except (BudgetExhausted, TimeoutError):
            hypothesis.update(status="timeout", branch_status="timeout")
            raise
        hypothesis["cas_seconds"] = monotonic() - started
        for part in result.get("components", [result]):
            self.state.metrics["coefficient_cache_hits"] = self.state.metrics.get(
                "coefficient_cache_hits", 0
            ) + part.get("reused_coefficient_system", False)
            self.state.metrics["algebraic_branches_resumed"] = self.state.metrics.get(
                "algebraic_branches_resumed", 0
            ) + part.get("resumed_algebraic_branches", 0)
        previous_count = len(self.state.solutions)
        candidates = self.state.store_candidates(identity, result)
        hypothesis["new_profiles"] = len(self.state.solutions) - previous_count
        hypothesis.update(
            status=result["status"],
            branch_status="unresolved"
            if result["status"] in {"inconclusive", "invalid_equation"}
            else result["status"],
            result=result,
            candidates=candidates,
        )
        if equivalences:
            self.state.metrics["catalog_equivalents_with_result"] = (
                self.state.metrics.get("catalog_equivalents_with_result", 0)
                + len(equivalences)
            )
            if result["status"] in {"verified", "inconsistent"}:
                hypothesis["catalog_reuses"] = equivalences
                self.state.metrics["catalog_results_reused"] = self.state.metrics.get(
                    "catalog_results_reused", 0
                ) + len(equivalences)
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

    @staticmethod
    def _unresolved_packet(
        systems: list[dict], *, include_trace: bool = True
    ) -> dict | None:
        rows = []
        for system in systems:
            parts = []
            for name in ("equations", "unknowns", "conditions", "relations"):
                values = [item["ast"] for item in system[name]]
                if not all(values):
                    return None
                parts.append({"op": "Tuple", "args": values})
            trace = []
            for step in system.get("elimination_steps", []) if include_trace else ():
                equation = step["equation"]
                conditions = [item["ast"] for item in step["relations"]]
                if (equation is not None and not equation["ast"]) or not all(
                    conditions
                ):
                    break
                trace.append(
                    {
                        "op": "Tuple",
                        "args": [
                            {
                                "op": "symbol",
                                "name": step["kind"],
                                "real": False,
                                "nonzero": False,
                            },
                            {
                                "op": "Tuple",
                                "args": [equation["ast"]]
                                if equation is not None
                                else [],
                            },
                            {"op": "Tuple", "args": conditions},
                        ],
                    }
                )
            parts.append({"op": "Tuple", "args": trace})
            rows.append({"op": "Tuple", "args": parts})
        return {"op": "Tuple", "args": rows} if rows else None

    def _coefficient_key(self, trial: SolveArgs) -> str:
        return fingerprint(
            self._solve_payload(
                trial.model_copy(
                    update={"operation": "coefficients", "elimination": "default"}
                )
            )
        )

    def _solve_payload(self, trial: SolveArgs) -> dict:
        return {
            "action": "solve",
            "equation": self.equation,
            "auxiliary": trial.auxiliary,
            "degree": trial.degree,
            "extend_domain": self.optimized,
            "family": trial.family,
            "auxiliary_parameters": self.auxiliary_parameters.get(trial.auxiliary, {}),
            "trial": trial.model_dump(exclude_defaults=True),
        }

    async def _compare(self, left: str, right: str, options: EquivalenceArgs) -> dict:
        if left == right and not options.specialize and not options.limit:
            return {"status": "equivalent", "method": "canonical_identity"}
        if not options.specialize.keys() <= set(self.equation["parameters"]):
            return {
                "status": "unproved",
                "reason": "specialization must name equation or phase parameters",
            }
        lhs = self.state.solutions[left].get("solution_identity")
        rhs = self.state.solutions[right].get("solution_identity")
        if self.state.solutions[left].get("implicit_auxiliary") != self.state.solutions[
            right
        ].get("implicit_auxiliary"):
            return {
                "status": "unproved",
                "reason": "auxiliary initial-value problems have not been matched",
            }
        if lhs is None or rhs is None or lhs["interval"] != rhs["interval"]:
            return {
                "status": "unproved",
                "reason": "validity domains have not been matched",
            }
        profiles = [lhs["profile"]["ast"], rhs["profile"]["ast"]]
        for groups in (("conditions", "relations"), ("exclusions",)):
            for item in (lhs, rhs):
                expressions = [expr["ast"] for group in groups for expr in item[group]]
                if not all(expressions):
                    return {
                        "status": "unproved",
                        "reason": "unsupported symbolic representation",
                    }
                profiles.append({"op": "Tuple", "args": expressions})
        if not all(profiles):
            return {
                "status": "unproved",
                "reason": "unsupported symbolic representation",
            }
        return await self.calculate(
            {
                "action": "compare_families",
                "profiles": profiles,
                "specialize": options.specialize,
                "limit": options.limit,
            },
            self.limits.tool_seconds,
        )
