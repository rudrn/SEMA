"""Compare search strategies using the same requests and resource ceilings."""

import argparse
import asyncio
import json
from pathlib import Path
from random import Random

from pydantic import ValidationError

from sema.application.contracts import EXTENSIONS, ResearchRequest, SearchBudget
from sema.bootstrap import running_manager
from sema.cli import read_request
from sema.config import Settings
from sema.mathematics.simplest_equations import REGISTRY

MODES = (
    "baseline",
    "heuristic",
    "heuristic_then_agent",
    "agent",
    "random_extension",
    "llm_extension",
    "discovery",
    "extended_heuristic",
)


def schedule(options: argparse.Namespace):
    rng = Random(options.seed)
    for repeat in range(options.agent_repeats):
        jobs = [
            (path, mode)
            for path in options.equations
            for mode in options.modes
            if options.paired
            or not repeat
            or mode in {"agent", "heuristic_then_agent", *EXTENSIONS}
        ]
        if options.paired:
            rng.shuffle(jobs)
        for path, mode in jobs:
            yield path, mode, repeat + 1


def problem(path: Path, blind: bool) -> dict:
    payload = read_request(path)
    if blind:
        for key in (
            "source",
            "auxiliary_equations",
            "auxiliary_parameters",
            "ansatz_families",
        ):
            payload.pop(key, None)
        if isinstance(payload.get("equation"), dict):
            payload["equation"].pop("name", None)
        payload["auxiliary_equations"] = list(REGISTRY)
    return payload


def prepare_request(
    source: dict,
    mode: str,
    repeat: int,
    options: argparse.Namespace,
    *,
    prefix: bool = False,
) -> ResearchRequest:
    """Validate the actual mode, including defaults and stage budgets."""
    return ResearchRequest.model_validate(
        {
            **source,
            "mode": mode,
            "expand_auxiliary_search": True,
            "editorial_review": False,
            "report_verbosity": "summary",
            "search_budget": SearchBudget(
                run_seconds=options.wall_seconds,
                tool_seconds=options.tool_seconds,
                cas_seconds=options.cas_seconds,
                tool_calls=options.prefix_calls if prefix else options.tool_calls,
                agent_steps=options.agent_steps,
                heuristic_cas_seconds=options.heuristic_cas_seconds
                if mode == "heuristic_then_agent"
                else None,
            ),
            "extension_seed": options.seed + repeat - 1,
            "open_extension": options.open_extension and mode == "llm_extension",
        }
    )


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
    if {"agent", "llm_extension", "discovery", "heuristic_then_agent"}.intersection(
        options.modes
    ) and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required for the agent comparison.")
    sources = {path: problem(path, options.blind) for path in options.equations}
    # Validate all inputs before starting a potentially paid series.
    first_requests = {
        (path, mode): prepare_request(source, mode, 1, options)
        for path, source in sources.items()
        for mode in options.modes
    }
    async with running_manager(settings) as manager:
        checkpoints = {}
        for path, mode, repeat in schedule(options):
            source = sources[path]
            request = (
                first_requests[path, mode]
                if repeat == 1
                else prepare_request(source, mode, repeat, options)
            )
            if options.paired and path not in checkpoints:
                prefix = prepare_request(
                    source, "heuristic", repeat, options, prefix=True
                )
                start = await manager.submit(prefix)
                initial = await manager.wait(start["id"])
                if initial["status"] not in {
                    "completed",
                    "budget_exhausted",
                } or not initial["research"].get("hypotheses"):
                    raise RuntimeError(
                        f"No usable checkpoint for {path.name}: {initial['reason']}"
                    )
                checkpoints[path] = {**initial["research"], "resumed_from": start["id"]}
            checkpoint = checkpoints.get(path)
            row = await manager.submit(request, checkpoint=checkpoint)
            finished = await manager.wait(row["id"])
            report = await manager.report_document(finished)
            metrics = report["research"].get("metrics", {})
            usage = report["research"].get("usage", {})
            print(
                json.dumps(
                    {
                        "equation": path.stem,
                        "mode": mode,
                        "repeat": repeat,
                        "run_id": row["id"],
                        "checkpoint": checkpoint["resumed_from"]
                        if checkpoint
                        else None,
                        "blind": options.blind,
                        "seed": request.extension_seed,
                        "open_extension": request.open_extension,
                        "status": report["status"],
                        "reason": report["reason"],
                        "planned_hypotheses": report["search_coverage"].get("planned"),
                        "model": usage.get("model"),
                        "tokens": usage.get("tokens", 0),
                        "model_turns_completed": usage.get("agent_steps", 0),
                        **{
                            k: v
                            for k, v in metrics.items()
                            if k
                            not in {
                                "verified_discoveries",
                                "family_discoveries",
                                "inherited_hypotheses",
                            }
                        },
                    }
                ),
                flush=True,
            )


def main(argv: list[str] | None = None) -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("equations", type=Path, nargs="+")
    parser.add_argument(
        "--modes", choices=MODES, nargs="+", default=("baseline", "heuristic", "agent")
    )
    parser.add_argument("--agent-repeats", type=int, default=1)
    parser.add_argument("--wall-seconds", type=float, default=defaults.max_run_seconds)
    parser.add_argument("--cas-seconds", type=float)
    parser.add_argument(
        "--heuristic-cas-seconds",
        type=float,
        help="First-stage CAS limit within the total, for heuristic_then_agent only.",
    )
    parser.add_argument("--tool-seconds", type=float, default=defaults.max_tool_seconds)
    parser.add_argument("--tool-calls", type=int, default=defaults.max_tool_calls)
    parser.add_argument("--agent-steps", type=int, default=defaults.max_agent_steps)
    parser.add_argument("--data-dir", type=Path, default=Path(".data/experiments"))
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Fork each strategy from the same heuristic checkpoint and shuffle each repeat.",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Remove names, source and manual catalog hints.",
    )
    parser.add_argument("--prefix-calls", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--open-extension",
        action="store_true",
        help="Separate exploratory arm permitting custom model proposals.",
    )
    options = parser.parse_args(argv)
    if (
        not 1 <= options.prefix_calls <= options.tool_calls
        or not 0 <= options.seed <= 2**63 - options.agent_repeats
    ):
        parser.error("Choose a valid prefix size and nonnegative seed.")
    if options.heuristic_cas_seconds is not None and (
        "heuristic_then_agent" not in options.modes
        or options.cas_seconds is None
        or not 0 < options.heuristic_cas_seconds < options.cas_seconds
    ):
        parser.error(
            "Use --heuristic-cas-seconds with heuristic_then_agent and a larger --cas-seconds."
        )
    if options.agent_repeats < 1:
        parser.error("--agent-repeats must be positive")
    try:
        asyncio.run(compare(options))
    except ValidationError as error:
        parser.error(
            "\n".join(
                f"{'.'.join(map(str, issue['loc'])) or 'request'} — {issue['msg']}"
                for issue in error.errors(
                    include_input=False, include_context=False, include_url=False
                )
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
