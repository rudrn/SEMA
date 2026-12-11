import json
from collections import Counter
from fractions import Fraction

from sema.application.trial import SolveArgs
from sema.tools.executor import ToolExecutor, trial_group

MIN_NONCONSTANT_HYPOTHESES = 2


def evaluated_nonconstant_hypotheses(tools: ToolExecutor) -> int:
    return len(_evaluated_keys(tools))


def _evaluated_keys(tools: ToolExecutor) -> set[str]:
    return {
        hypothesis["trial_key"]
        for hypothesis in tools.state.hypotheses.values()
        if hypothesis["degree"]
        and (result := hypothesis.get("result"))
        and any(
            "coefficient_system" in component
            for component in result.get("components", [result])
        )
    }


def nonconstant_trials(tools: ToolExecutor) -> list[SolveArgs]:
    return tools.admissible_trials()


def next_trial(tools: ToolExecutor, pending: list[SolveArgs]) -> SolveArgs:
    if tools.request.mode == "baseline" or not tools.optimized:
        if tools.request.mode == "baseline":
            return pending[0]
        orders = set(tools.state.analysis.get("pole_orders", []))
        matching = (trial for trial in pending if trial.degree in orders)
        return next(matching, pending[0])
    analysis = tools.state.analysis
    orders = {Fraction(order) for order in analysis.get("pole_orders", [])} | {
        Fraction(item["pole_order"]["text"])
        for item in analysis.get("fractional_pole_orders", [])
    }
    attempted = Counter()
    auxiliary_attempts = Counter()
    discoveries = Counter()
    for item in tools.state.hypotheses.values():
        if "group" not in item:
            continue
        group = item["group"]
        attempted[group] += 1
        if item["degree"]:
            auxiliary_attempts[item["auxiliary"]] += 1
        discoveries[group] += item.get("new_profiles", 0)

    def priority(trial: SolveArgs) -> tuple:
        group = trial_group(trial)
        samples = attempted[group]
        symbolic = sum(item.mode != "fixed" for item in trial.coefficients.values())
        size = tools.complexity(trial)["score"]
        override = tools.state.priorities.get(tools.trial_key(trial), 0)
        balanced = (
            Fraction(trial.degree, trial.root_degree or 1) in orders or not orders
        )
        seed = group == "base" and trial.family == "polynomial"
        uncovered = not auxiliary_attempts[trial.auxiliary]
        preferred = trial.auxiliary in tools.request.auxiliary_equations
        return (
            not balanced,
            not uncovered,
            uncovered and not seed,
            uncovered and not preferred,
            samples > 0 and override <= 0,
            samples // 2 - override,
            # In a new group, try the joint search before fixed-coefficient
            # slices. The operation budget separately limits expensive systems.
            bool(trial.coefficients)
            and any(value.mode == "fixed" for value in trial.coefficients.values())
            and not samples,
            Fraction(size * (samples + 1), samples + 1 + min(2, discoveries[group])),
            -symbolic,
        )

    return min(pending, key=priority)


def planned_coverage(tools: ToolExecutor, reason: str | None = None) -> dict:
    planned = {
        item["trial_key"]
        for item in tools.state.analysis.get("admissible_hypotheses", [])
    }
    attempted = {
        key
        for item in tools.state.hypotheses.values()
        if item["degree"]
        for key in [
            item["trial_key"],
            *(alias["trial_key"] for alias in item.get("aliases", [])),
        ]
    }
    evaluated = _evaluated_keys(tools)
    analytical_keys = {
        item["canonical_key"]: item["trial_key"]
        for item in tools.state.analysis.get("admissible_hypotheses", [])
        if "canonical_key" in item
    }
    for item in tools.state.hypotheses.values():
        if representative := analytical_keys.get(item.get("canonical_key")):
            attempted.add(representative)
            if item["trial_key"] in evaluated:
                evaluated.add(representative)
    groups: dict[str, dict[str, int]] = {}
    if tools.request.expand_auxiliary_search:
        for trial in tools.state.analysis.get("admissible_hypotheses", []):
            counts = groups.setdefault(
                trial["group"], {"planned": 0, "attempted": 0, "evaluated": 0}
            )
            counts["planned"] += 1
            counts["attempted"] += trial["trial_key"] in attempted
            counts["evaluated"] += trial["trial_key"] in evaluated
    return {
        "planned": len(planned),
        "attempted": len(attempted & planned),
        "evaluated": len(evaluated & planned),
        **({"groups": groups} if groups else {}),
        **(
            {"exploratory_attempted": len(attempted - planned)}
            if attempted - planned
            else {}
        ),
        "reason": "reduction_unavailable" if tools.needs_reduction else reason,
    }


async def _retry_interrupted(tools: ToolExecutor) -> None:
    if tools.state.resumed_from:
        previous = next(
            (
                item
                for item in reversed(list(tools.state.hypotheses.values()))
                if item.get("trial")
                and item["status"] in {"interrupted", "cancelled", "budget_exhausted"}
                and not any(
                    other.get("retry_of") == item["id"]
                    for other in tools.state.hypotheses.values()
                )
            ),
            None,
        )
        if previous:
            await tools.dispatch(
                "list_hypotheses", json.dumps({"id": previous["id"], "retry": True})
            )


async def complete_hypothesis_coverage(tools: ToolExecutor) -> None:
    exhaustive = (
        tools.request.mode in {"baseline", "heuristic"}
        or tools.limits.agent_steps is None
        or tools.request.adaptive_search
        or tools.request.expand_auxiliary_search
    )
    if (
        exhaustive
        and "constant" in tools.request.target_solution_types
        and not any(item["degree"] == 0 for item in tools.state.hypotheses.values())
    ):
        trial = SolveArgs(
            auxiliary=tools.request.auxiliary_equations[0],
            family=tools.request.ansatz_families[0],
            degree=0,
        )
        await tools.state.event("coverage_hypothesis_selected", **trial.model_dump())
        await tools.dispatch("solve_with_ansatz", trial.model_dump_json())
    if "nonconstant" not in tools.request.target_solution_types:
        return
    if tools.needs_reduction:
        await tools.state.event("coverage_phase_selected")
        await tools.dispatch("select_traveling_wave", "{}", phase_origin="coverage")
        if tools.needs_reduction:
            return
    await _retry_interrupted(tools)
    pending_keys = {item["trial_key"] for item in tools.pending_trials()}
    pending = [
        trial
        for trial in nonconstant_trials(tools)
        if tools.trial_key(trial) in pending_keys
    ]
    while pending:
        if (
            not exhaustive
            and evaluated_nonconstant_hypotheses(tools) >= MIN_NONCONSTANT_HYPOTHESES
        ):
            return
        trial = next_trial(tools, pending)
        pending.remove(trial)
        await tools.state.event("coverage_hypothesis_selected", **trial.model_dump())
        await tools.dispatch("solve_with_ansatz", trial.model_dump_json())

    if tools.state.resumed_from and tools.optimized:
        retried = {item.get("retry_of") for item in tools.state.hypotheses.values()}
        for trial in nonconstant_trials(tools):
            key = tools.trial_key(trial)
            previous = next(
                (
                    item
                    for item in tools.state.hypotheses.values()
                    if item["trial_key"] == key
                ),
                None,
            )
            if (
                previous
                and previous["id"] not in retried
                and (
                    previous.get("branch_status") in {"timeout", "unresolved"}
                    or previous.get("result", {}).get("unresolved_branches")
                )
            ):
                await tools.dispatch(
                    "list_hypotheses", json.dumps({"prioritize": key, "retry": True})
                )


async def deterministic(tools: ToolExecutor) -> str:
    if tools.optimized or tools.request.adaptive_search:
        await complete_hypothesis_coverage(tools)
        return (
            "no_profile_reduction_selected"
            if tools.needs_reduction
            else "catalog_exhausted"
        )
    targets = tools.request.target_solution_types
    if "nonconstant" in targets and tools.needs_reduction:
        await tools.dispatch("select_traveling_wave", "{}")
    await _retry_interrupted(tools)
    data = tools.state.analysis
    orders = set(data.get("pole_orders", data.get("logistic_degrees", [])))
    catalog = tools.catalog()
    if "constant" in targets and not any(
        item["degree"] == 0 for item in tools.state.hypotheses.values()
    ):
        await tools.dispatch(
            "solve_with_ansatz",
            json.dumps(
                {
                    "degree": 0,
                    "auxiliary": catalog[0]["id"],
                    "family": tools.request.ansatz_families[0],
                }
            ),
        )
    if "nonconstant" in targets:
        if tools.needs_reduction:
            return "no_profile_reduction_selected"
        for entry in catalog:
            for family, admissible in entry["weights"].items():
                degrees = [degree for degree in admissible if degree in orders]
                if not degrees and admissible:
                    degrees = admissible
                    await tools.state.event(
                        "bounded_degree_search",
                        auxiliary=entry["id"],
                        family=family,
                        max_degree=tools.limits.max_degree,
                        reason="no balance-selected degree within the search budget",
                    )
                for degree in degrees:
                    trial = SolveArgs(
                        auxiliary=entry["id"], family=family, degree=degree
                    )
                    if any(
                        item.get("trial_key") == tools.trial_key(trial)
                        for item in tools.state.hypotheses.values()
                    ):
                        continue
                    await tools.dispatch(
                        "solve_with_ansatz",
                        json.dumps(
                            {
                                "degree": degree,
                                "auxiliary": entry["id"],
                                "family": family,
                            }
                        ),
                    )
    return "deterministic_search_finished"
