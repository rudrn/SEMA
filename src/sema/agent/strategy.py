import json

from sema.tools.executor import ToolExecutor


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
