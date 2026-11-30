import json
from collections import defaultdict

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
    analysis = tools.state.analysis
    balance = set(analysis.get("pole_orders", analysis.get("logistic_degrees", [])))
    trials = sorted(
        tools.admissible_trials(),
        key=lambda trial: (
            trial.degree not in balance and trial.root_degree is None,
            5
            if trial.root_degree is not None
            else 4
            if trial.coefficients and trial.auxiliary in {"cubic", "quartic"}
            else 3
            if trial.family == "mixed"
            else 2
            if trial.coefficients
            else 1
            if trial.auxiliary in {"cubic", "quartic"}
            else 0,
            trial.degree,
        ),
    )
    if not tools.request.expand_auxiliary_search:
        return trials
    buckets = defaultdict(list)
    for trial in trials:
        buckets[trial_group(trial)].append(trial)
    # Give each enabled family a trial before spending the remaining budget on
    # more variants of the same family.
    return [
        bucket[index]
        for index in range(max(map(len, buckets.values()), default=0))
        for bucket in buckets.values()
        if index < len(bucket)
    ]


def planned_coverage(tools: ToolExecutor, reason: str | None = None) -> dict:
    planned = {
        item["trial_key"]
        for item in tools.state.analysis.get("admissible_hypotheses", [])
    }
    attempted = {
        item["trial_key"] for item in tools.state.hypotheses.values() if item["degree"]
    }
    evaluated = _evaluated_keys(tools)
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


async def complete_hypothesis_coverage(tools: ToolExecutor) -> None:
    exhaustive = (
        tools.limits.agent_steps is None
        or tools.request.adaptive_search
        or tools.request.expand_auxiliary_search
    )
    attempted = {item["trial_key"] for item in tools.state.hypotheses.values()}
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
    for trial in nonconstant_trials(tools):
        if (
            not exhaustive
            and evaluated_nonconstant_hypotheses(tools) >= MIN_NONCONSTANT_HYPOTHESES
        ):
            return
        if tools.trial_key(trial) in attempted:
            continue
        await tools.state.event("coverage_hypothesis_selected", **trial.model_dump())
        await tools.dispatch("solve_with_ansatz", trial.model_dump_json())


async def deterministic(tools: ToolExecutor) -> str:
    targets = tools.request.target_solution_types
    if "nonconstant" in targets and tools.needs_reduction:
        await tools.dispatch("select_traveling_wave", "{}")
    data = tools.state.analysis
    orders = set(data.get("pole_orders", data.get("logistic_degrees", [])))
    catalog = tools.catalog()
    if "constant" in targets:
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
        if tools.request.adaptive_search or tools.request.expand_auxiliary_search:
            for trial in nonconstant_trials(tools):
                await tools.dispatch("solve_with_ansatz", trial.model_dump_json())
            return "catalog_exhausted"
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
