import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from sema.application.contracts import ResearchRequest
from sema.application.ports import QueueFull
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.reporting.files import report_path
from sema.reporting.renderer import markdown

MAX_REQUEST_BYTES = 64 * 1024


async def run(request: ResearchRequest, settings: Settings) -> dict:
    async with running_manager(settings) as manager:
        row = await manager.submit(request)
        finished = await manager.wait(row["id"])
        return await manager.report_document(finished)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search for exact particular solutions with SEMA."
    )
    parser.add_argument(
        "request", type=Path, help="JSON file containing a ResearchRequest"
    )
    parser.add_argument("--mode", choices=("deterministic", "agent"))
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "pdf"),
        default="markdown",
        help="stdout format. The pdf option prints the generated file path",
    )
    options = parser.parse_args(argv)
    try:
        with options.request.open("rb") as source:
            content = source.read(MAX_REQUEST_BYTES + 1)
        if len(content) > MAX_REQUEST_BYTES:
            raise ValueError("research request is too large")
        payload = json.loads(content)
        if options.mode is not None and isinstance(payload, dict):
            payload["mode"] = options.mode
        request = ResearchRequest.model_validate(payload)
        settings = Settings()
        result = asyncio.run(run(request, settings))
    except KeyboardInterrupt:
        return 130
    except ValidationError as error:
        for issue in error.errors(
            include_input=False, include_context=False, include_url=False
        ):
            location = ".".join(map(str, issue["loc"])) or "request"
            print(f"{location} — {issue['msg']}", file=sys.stderr)
        return 2
    except (ValueError, OSError, QueueFull, SQLAlchemyError) as error:
        print(
            f"SEMA — {type(error).__name__}: {error}"
            if not isinstance(error, SQLAlchemyError)
            else "SEMA — database operation failed",
            file=sys.stderr,
        )
        return 2
    if options.format == "pdf":
        path = report_path(settings.reports_dir, result, "pdf")
        if not path.is_file():
            print("SEMA — PDF export is unavailable", file=sys.stderr)
            return 1
        print(path)
    elif options.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        path = report_path(settings.reports_dir, result)
        if path.is_file():
            sys.stdout.buffer.write(path.read_bytes())
        else:
            print(markdown(result))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
