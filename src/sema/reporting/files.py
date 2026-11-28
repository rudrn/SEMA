import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from .pdf import MAX_MARKDOWN_BYTES, render_pdf
from .renderer import markdown


def report_path(
    directory: Path, run_id: str, extension: Literal["md", "pdf"] = "md"
) -> Path:
    return directory / f"{UUID(run_id)}.{extension}"


def _publish(target: Path, content: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=target.parent, prefix=".report-", delete=False)
    try:
        with temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        try:
            os.link(temp.name, target)
        except FileExistsError:
            if not target.is_file():
                raise
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save_reports(directory: Path, report: dict) -> None:
    source = report_path(directory, report["id"])
    if not source.is_file():
        _publish(source, markdown(report).encode("utf-8"))
    target = report_path(directory, report["id"], "pdf")
    if not target.is_file():
        with source.open("rb") as stream:
            content = stream.read(MAX_MARKDOWN_BYTES + 1)
        _publish(target, render_pdf(content))
