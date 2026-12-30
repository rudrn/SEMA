import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import get_args
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from sema.application.contracts import MAX_REQUEST_BYTES, ResearchRequest, SearchMode
from sema.application.ports import QueueFull, RunConflict
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.reporting.files import archive_path, report_path
from sema.reporting.renderer import markdown


def read_request(path: Path) -> dict:
    """Load a bounded JSON object before applying CLI-specific overrides."""
    with path.open("rb") as source:
        content = source.read(MAX_REQUEST_BYTES + 1)
    if len(content) > MAX_REQUEST_BYTES:
        raise ValueError("research request is too large")
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("research request must be a JSON object")
    return payload


async def run(
    request: ResearchRequest | None, settings: Settings, *, resume: str | None = None
) -> dict:
    async with running_manager(settings) as manager:
        if resume is not None:
            row = await manager.resume(resume)
            if row is None:
                raise RunConflict("run not found")
        else:
            assert request is not None
            row = await manager.submit(request)
        finished = await manager.wait(row["id"])
        return await manager.report_document(finished)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search for exact particular solutions with SEMA."
    )
    parser.add_argument(
        "request", type=Path, nargs="?", help="JSON file containing a ResearchRequest"
    )
    parser.add_argument("--mode", choices=get_args(SearchMode))
    parser.add_argument("--resume", type=UUID, help="Continue a prior terminal run")
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "typst", "pdf"),
        default="markdown",
        help="stdout format. The typst and pdf options print the generated file path",
    )
    parser.add_argument("--verbosity", choices=("summary", "standard", "detailed"))
    options = parser.parse_args(argv)
    if bool(options.request) == bool(options.resume):
        parser.error("provide a request file or --resume")
    if options.resume and (options.mode or options.verbosity):
        parser.error("a resumed run uses the original request")
    try:
        request = None
        if options.request:
            payload = read_request(options.request)
            if options.mode is not None:
                payload["mode"] = options.mode
            elif payload.get("expand_auxiliary_search"):
                payload.setdefault("mode", "heuristic")
            if options.verbosity is not None:
                payload["report_verbosity"] = options.verbosity
            request = ResearchRequest.model_validate(payload)
        settings = Settings()
        result = asyncio.run(
            run(
                request,
                settings,
                resume=str(options.resume) if options.resume else None,
            )
        )
    except KeyboardInterrupt:
        return 130
    except ValidationError as error:
        for issue in error.errors(
            include_input=False, include_context=False, include_url=False
        ):
            location = ".".join(map(str, issue["loc"])) or "request"
            print(f"{location} — {issue['msg']}", file=sys.stderr)
        return 2
    except (ValueError, OSError, QueueFull, RunConflict, SQLAlchemyError) as error:
        print(
            f"SEMA — {type(error).__name__}: {error}"
            if not isinstance(error, SQLAlchemyError)
            else "SEMA — database operation failed",
            file=sys.stderr,
        )
        return 2
    if options.format in ("typst", "pdf"):
        extension = "typ" if options.format == "typst" else "pdf"
        path = report_path(settings.reports_dir, result, extension)
        archive = archive_path(settings.report_archive_dir, result["id"], extension)
        if (
            not archive.is_file()
            or not path.is_file()
            or path.read_bytes() != archive.read_bytes()
        ):
            print(f"SEMA — {options.format} export is unavailable", file=sys.stderr)
            return 1
        print(path)
    elif options.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        path = archive_path(settings.report_archive_dir, result["id"], "md")
        if path.is_file():
            sys.stdout.buffer.write(path.read_bytes())
        else:
            print(markdown(result))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
