import json

from sema.tools.executor import ToolExecutor


async def deterministic(tools: ToolExecutor) -> str:
    data = tools.state.analysis
    degrees = [
        degree
        for degree in data.get("logistic_degrees", [])
        if 0 < degree <= tools.limits.max_degree
    ]
    targets = tools.request.target_solution_types
    if "constant" in targets:
        await tools.dispatch("solve_with_ansatz", '{"degree":0}')
    if "nonconstant" in targets:
        if not degrees:
            degrees = list(range(1, tools.limits.max_degree + 1))
            await tools.state.event(
                "bounded_degree_search",
                max_degree=tools.limits.max_degree,
                reason="no balance-selected degree within the search budget",
            )
        for degree in degrees:
            await tools.dispatch("solve_with_ansatz", json.dumps({"degree": degree}))
    return "deterministic_search_finished"
