"""Compare search strategies using the same requests and resource ceilings."""

import argparse
import asyncio
import json
from itertools import product
from pathlib import Path

from sema.application.contracts import ResearchRequest, SearchBudget
from sema.bootstrap import running_manager
from sema.config import Settings

MODES = ("baseline", "heuristic", "agent")


async def compare(options: argparse.Namespace) -> None:
    settings = Settings(
        data_dir=options.data_dir,
        database_url=None,
        reports_dir=options.data_dir / "reports",
        max_concurrent_runs=1,
        max_tool_calls=options.tool_calls,
        max_agent_steps=options.agent_steps,
        max_run_seconds=options.wall_seconds,
        max_tool_seconds=options.tool_seconds,
    )
    if "agent" in options.modes and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required for the agent comparison.")
    budget = SearchBudget(
        run_seconds=options.wall_seconds,
        tool_seconds=options.tool_seconds,
        cas_seconds=options.cas_seconds,
        tool_calls=options.tool_calls,
        agent_steps=options.agent_steps,
    )
    async with running_manager(settings) as manager:
        for path, mode in product(options.equations, options.modes):
            source = ResearchRequest.model_validate_json(path.read_bytes())
            for repeat in range(options.agent_repeats if mode == "agent" else 1):
                request = source.model_copy(
                    update={
                        "mode": mode,
                        "expand_auxiliary_search": True,
                        "report_verbosity": "summary",
                        "editorial_review": False,
                        "search_budget": budget,
                    }
                )
                row = await manager.submit(request)
                finished = await manager.wait(row["id"])
                report = await manager.report_document(finished)
                metrics = report["research"].get("metrics", {})
                usage = report["research"].get("usage", {})
                model_participated = any(
                    event["kind"] == "agent_turn"
                    and event["payload"].get("tool_count", 0) > 0
                    for event in report["events"]
                )
                provider_failure = next(
                    (
                        event["payload"]["reason"]
                        for event in report["events"]
                        if event["kind"] == "agent_provider_unavailable"
                    ),
                    None,
                )
                effective_mode = mode
                if mode == "agent" and (provider_failure or not model_participated):
                    effective_mode = "agent_with_fallback"
                print(
                    json.dumps(
                        {
                            "equation": path.stem,
                            "mode": mode,
                            "effective_mode": effective_mode,
                            "provider_failure": provider_failure,
                            "repeat": repeat + 1,
                            "run_id": row["id"],
                            "status": report["status"],
                            "reason": report["reason"],
                            "planned_hypotheses": report["search_coverage"].get(
                                "planned"
                            ),
                            "tokens": usage.get("tokens", 0),
                            "model_turns_completed": usage.get("agent_steps", 0),
                            "model_participated": model_participated,
                            **{
                                key: value
                                for key, value in metrics.items()
                                if key
                                not in {"verified_discoveries", "family_discoveries"}
                            },
                        }
                    ),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("equations", type=Path, nargs="+")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--agent-repeats", type=int, default=1)
    parser.add_argument("--wall-seconds", type=float, default=90)
    parser.add_argument("--cas-seconds", type=float)
    parser.add_argument("--tool-seconds", type=float, default=12)
    parser.add_argument("--tool-calls", type=int, default=48)
    parser.add_argument("--agent-steps", type=int, default=6)
    parser.add_argument("--data-dir", type=Path, default=Path(".data/experiments"))
    options = parser.parse_args()
    if options.agent_repeats < 1:
        parser.error("--agent-repeats must be positive")
    asyncio.run(compare(options))


if __name__ == "__main__":
    main()
