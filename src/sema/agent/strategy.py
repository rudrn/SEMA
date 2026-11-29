import json

from sema.tools.executor import ToolExecutor
from sema.tools.registry import SolveArgs

MIN_NONCONSTANT_HYPOTHESES = 2


def _coverage_key(auxiliary: str, family: str, degree: int) -> tuple[str, str, int]:
    # For the logistic law, Q'/Q = Q - 1 gives the same polynomial space.
    return auxiliary, "polynomial" if auxiliary == "logistic" else family, degree


def evaluated_nonconstant_hypotheses(tools: ToolExecutor) -> int:
    return len(
        {
            _coverage_key(
                hypothesis["auxiliary"],
                hypothesis.get("family", "polynomial"),
                hypothesis["degree"],
            )
            for hypothesis in tools.state.hypotheses.values()
            if hypothesis["degree"]
            and (result := hypothesis.get("result"))
            and any(
                "ansatz" in component
                for component in result.get("components", [result])
            )
        }
    )


def _hypothesis_keys(tools: ToolExecutor) -> set[tuple[str, str, int]]:
    return {
        _coverage_key(
            item["auxiliary"], item.get("family", "polynomial"), item["degree"]
        )
        for item in tools.state.hypotheses.values()
    }


def nonconstant_trials(tools: ToolExecutor) -> list[SolveArgs]:
    analysis = tools.state.analysis
    balance = set(analysis.get("pole_orders", analysis.get("logistic_degrees", [])))
    trials = {}
    for entry in tools.catalog():
        for family, weights in entry["weights"].items():
            for degree in weights:
                key = _coverage_key(entry["id"], family, degree)
                trial = SolveArgs(auxiliary=entry["id"], family=family, degree=degree)
                if key not in trials or family == "polynomial":
                    trials[key] = trial
    return sorted(
        trials.values(), key=lambda trial: (trial.degree not in balance, trial.degree)
    )


def attempted_nonconstant_hypotheses(tools: ToolExecutor) -> int:
    return sum(degree > 0 for _, _, degree in _hypothesis_keys(tools))


async def complete_hypothesis_coverage(tools: ToolExecutor) -> None:
    exhaustive = tools.limits.agent_steps is None
    attempted = _hypothesis_keys(tools)
    if (
        exhaustive
        and "constant" in tools.request.target_solution_types
        and not any(degree == 0 for _, _, degree in attempted)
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
        if _coverage_key(trial.auxiliary, trial.family, trial.degree) in attempted:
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
