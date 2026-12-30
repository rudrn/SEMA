"""Build a per-analysis hypothesis catalog and retain proven equivalences."""

from fractions import Fraction
from functools import cached_property

from sema.agent.state import ResearchState, fingerprint
from sema.application.contracts import ResearchRequest
from sema.application.trial import FixedCoefficient, SolveArgs, SymbolicCoefficient
from sema.mathematics.simplest_equations import (
    COEFFICIENTS,
    REGISTRY,
    equivalent_family,
)

from .hypothesis_identity import affine_transport, canonical_law
from .planning import trial_group


class HypothesisPlan:
    def __init__(
        self,
        request: ResearchRequest,
        max_degree: int,
        state: ResearchState,
        equation: dict,
    ) -> None:
        self.request = request
        self.max_degree = max_degree
        self.state = state
        self.equation = equation
        self.auxiliary_parameters = request.auxiliary_parameters.scalars()
        self.explicit_auxiliary_parameters = request.auxiliary_parameters.scalars(
            explicit_only=True
        )
        self._canonical: dict[str, list[dict]] = {}
        self._queue: dict[str, SolveArgs] | None = None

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
                        for degree in range(1, self.max_degree + 1)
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
            "heuristic_then_agent",
            "random_extension",
            "llm_extension",
            "discovery",
            "extended_heuristic",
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
            canonical_trial,
            configured,
            rescale_phase=bool(self.state.analysis.get("selected_wave")),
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

    def complexity(self, trial: SolveArgs) -> dict:
        if trial.auxiliary == "energy":
            return {"basis_terms": 1, "unknowns": len(trial.coefficients), "score": 16}
        entry = REGISTRY[trial.auxiliary]
        terms = len(trial.basis or entry.basis(trial.degree, trial.family))
        unknowns = (
            terms
            + trial.denominator_degree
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
                if order.denominator > 4 or order.numerator > self.max_degree:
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

    def representative(self, canonical: str) -> SolveArgs | None:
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
                "expression",
                "profile_power",
                "denominator_degree",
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
        return pending_hypotheses(
            self.state.analysis, list(self.state.hypotheses.values())
        )

    def describe(self) -> None:
        trials = []
        if "nonconstant" in self.request.target_solution_types:
            for trial in self.admissible_trials():
                key = self.canonical_key(trial)[0]
                item = {
                    "auxiliary": trial.auxiliary,
                    "family": trial.family,
                    "weight": trial.degree,
                    "trial_key": self.trial_key(trial),
                    "group": trial_group(trial),
                    "status": "pending",
                    **self.trial_options(trial),
                }
                if self.optimized:
                    item.update(canonical_key=key, complexity=self.complexity(trial))
                if key in self._canonical:
                    item["aliases"] = self._canonical[key]
                trials.append(item)
        self.state.analysis["admissible_hypotheses"] = trials
        self.state.metrics["catalog_aliases"] = sum(map(len, self._canonical.values()))

    def equivalences(self, trial: SolveArgs, canonical: str) -> list[dict]:
        planned = self.representative(canonical)
        if planned is None:
            return []
        members = [
            planned,
            *(
                SolveArgs.model_validate(item["trial"])
                for item in self._canonical.get(canonical, [])
            ),
        ]
        return [
            self.alias(trial, item, self.canonical_key(item)[1])
            for item in members
            if item != trial
        ]


def pending_hypotheses(analysis: dict, hypotheses: list[dict]) -> list[dict]:
    """Apply the same identity rules to the live queue and the published report."""
    keys = {
        key
        for h in hypotheses
        for key in (
            h.get("trial_key"),
            *(a.get("trial_key") for a in h.get("aliases", [])),
        )
        if key is not None
    }
    classes = {h["canonical_key"] for h in hypotheses if h.get("canonical_key")}
    legacy = None
    pending = []
    for trial in analysis.get("admissible_hypotheses", []):
        if trial.get("canonical_key") in classes or trial.get("trial_key") in keys:
            continue
        if not trial.get("trial_key"):
            # Earlier snapshots only recorded the law, family and degree.
            if legacy is None:
                legacy = {
                    (
                        h["auxiliary"],
                        equivalent_family(
                            h["auxiliary"], h.get("family", "polynomial")
                        ),
                        h["degree"],
                    )
                    for h in hypotheses
                }
            law = trial["auxiliary"]
            if (
                law,
                equivalent_family(law, trial["family"]),
                trial["weight"],
            ) in legacy:
                continue
        pending.append(trial)
    return pending
