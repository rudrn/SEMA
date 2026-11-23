"""Command-line entry point for SEM Core."""

from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path

from .adapters.json_codec import decode_request, encode_response
from .adapters.json_requests import benchmark_json, solve_json, verify_json
from .settings import load_settings
from .simplest import list_auxiliary_equations


_COMMANDS = {"solve": solve_json, "verify": verify_json, "benchmark": benchmark_json}


def main(argv=None) -> int:
    args = _parse_arguments(argv)
    try:
        result = _run_command(args.command, args.config)
        print(encode_response(result))
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        print(encode_response({"status": "invalid_input", "diagnostics": [str(exc) or type(exc).__name__]}))
        return 2
    return _exit_code(args.command, result)


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(prog="sem-core")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the eight registered auxiliary equations").set_defaults(config=None)
    for name in _COMMANDS:
        command = commands.add_parser(name)
        command.add_argument("config", nargs="?" if name == "benchmark" else None,
                             help="path to a JSON configuration")
    return parser.parse_args(argv)


def _run_command(command, config):
    if command == "list":
        return {"equations": list_auxiliary_equations()}
    settings = load_settings()
    source = files("sem_core").joinpath("data", "fisher.json") if config is None else Path(config)
    with source.open("rb") as handle:
        payload = handle.read(settings.max_request_bytes + 1)
    request = decode_request(payload, max_bytes=settings.max_request_bytes)
    limits = settings.limits_for(request.get("limits", {}))
    return _COMMANDS[command](request, limits)


def _exit_code(command, result):
    if command == "solve":
        return 0 if result.status == "solved" else 1
    if command == "verify":
        return 0 if result.status in {"exact_verified", "conditional_exact"} else 1
    if command == "benchmark":
        return 0 if result["status"] == "solved" and result["matched_expected"] is not False else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
