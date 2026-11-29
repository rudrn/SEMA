import json

from pydantic import ValidationError

from sema.agent.state import ResearchState, fingerprint
from sema.application.contracts import EquationSpec, ResearchRequest
from sema.application.process import MathExecutor
from sema.config import Limits
from sema.mathematics.simplest_equations import REGISTRY

from .registry import TOOLS, SolveArgs, VerifyArgs


class BudgetExhausted(Exception):
    """A run cannot spend another unit of its current budget."""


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

    @property
    def needs_reduction(self) -> bool:
        return (
            self.equation["kind"] == "pde" and self.equation["traveling_wave"] is None
        )

    def catalog(self) -> list[dict]:
        return [
            {
                "id": name,
                "pole_order": REGISTRY[name].pole_order,
                "velocity_weight": REGISTRY[name].velocity_weight,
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
                    for family in self.request.ansatz_families
                },
            }
            for name in self.request.auxiliary_equations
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
            case "find_dominant_balance", _:
                return {
                    "status": data["status"],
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
                        for balance in data.get("balances", [])[:6]
                    ],
                    "excluded_count": len(data.get("excluded_balances", [])),
                }
            case "list_simplest_equations", _:
                return {
                    "status": "ok",
                    "equations": self.catalog(),
                }
            case "list_hypotheses", _:
                return {
                    "status": "ok",
                    "hypotheses": [
                        {
                            "id": item["id"],
                            "degree": item["degree"],
                            "auxiliary": item["auxiliary"],
                            "family": item.get("family", "polynomial"),
                            "status": item["status"],
                        }
                        for item in self.state.hypotheses.values()
                    ],
                }
            case "verify_solution", VerifyArgs(candidate_id=identity):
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
                return {"status": "finished"}
            case "solve_with_ansatz", SolveArgs(
                auxiliary=auxiliary, degree=degree, family=family
            ):
                if degree and self.needs_reduction:
                    return await self._error(name, "profile_reduction_required")
                if degree > self.limits.max_degree:
                    return await self._error(name, "degree_exceeds_budget")
                target = "nonconstant" if degree else "constant"
                if target not in self.request.target_solution_types:
                    return await self._error(name, "solution_type_excluded")
                if auxiliary not in self.request.auxiliary_equations:
                    return await self._error(name, "auxiliary_excluded")
                if family not in self.request.ansatz_families:
                    return await self._error(name, "ansatz_family_excluded")
                if degree and degree not in next(
                    item["weights"][family]
                    for item in self.catalog()
                    if item["id"] == auxiliary
                ):
                    return await self._error(name, "unsupported_ansatz_weight")
                return await self._solve(auxiliary, degree, family)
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

    async def _solve(self, auxiliary: str, degree: int, family: str) -> dict:
        hypothesis = {
            "auxiliary": auxiliary,
            "degree": degree,
            "parent_id": None,
            "transformations": [self.selected_wave]
            if degree and self.selected_wave
            else [],
        }
        if degree == 0:
            # A scalar constant has no auxiliary phase or domain.
            hypothesis["auxiliary"] = auxiliary = "logistic"
            family = "polynomial"
        if family != "polynomial":
            hypothesis["family"] = family
        identity = fingerprint(hypothesis)[:24]
        if identity in self.state.hypotheses:
            await self.state.event("hypothesis_duplicate", id=identity)
            return {"status": "duplicate", "id": identity}
        hypothesis.update(id=identity, status="running")
        self.state.hypotheses[identity] = hypothesis
        await self.state.event(
            "hypothesis_started",
            id=identity,
            auxiliary=auxiliary,
            degree=degree,
            family=family,
        )
        result = await self.math(
            {
                "action": "solve",
                "equation": self.equation,
                "auxiliary": auxiliary,
                "degree": degree,
                "family": family,
                "auxiliary_parameters": self.auxiliary_parameters.get(auxiliary, {}),
            },
            self.limits.tool_seconds,
        )
        candidates = self.state.store_candidates(identity, result)
        hypothesis.update(status=result["status"], result=result, candidates=candidates)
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
            "candidates": candidates[:12],
            "candidate_count": len(candidates),
            "inconsistent_branches": result.get("inconsistent_branches"),
            "unresolved_branches": result.get("unresolved_branches"),
        }
