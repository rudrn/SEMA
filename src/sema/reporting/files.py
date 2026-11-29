import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from .pdf import MAX_MARKDOWN_BYTES, render_pdf
from .renderer import commentary_markdown, markdown


def report_path(
    directory: Path, report: dict, extension: Literal["md", "pdf"] = "md"
) -> Path:
    equation = report["input"]["equation"]
    expression = "".join(equation["expression"].split())
    identity = [
        equation["kind"],
        equation["dependent"],
        equation["independent"],
        expression,
    ]
    encoded = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    label = _slug(equation.get("name") or "")
    if not label:
        operators = str.maketrans(
            {"+": " plus ", "-": " minus ", "/": " over ", "*": " "}
        )
        readable = expression.replace("**", " pow ").translate(operators)
        label = _slug(f"{equation['kind']}-{readable}")
    run_id = UUID(report["id"])
    return directory / f"{label}--{digest}" / f"{label}--{run_id}.{extension}"


def _slug(label: str) -> str:
    normalized = unicodedata.normalize("NFKC", label).casefold()
    return re.sub(r"[\W_]+", "-", normalized).strip("-")[:48].rstrip("-")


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


def _publish_json(target: Path, document: dict) -> None:
    if not target.is_file():
        content = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
        _publish(target, (content + "\n").encode("utf-8"))


def save_reports(directory: Path, report: dict) -> None:
    source = report_path(directory, report)
    if not source.is_file():
        _publish(source, markdown(report).encode("utf-8"))
    _publish_json(source.with_suffix(".input.json"), report["input"])
    research = {
        key: value
        for key, value in report["research"].items()
        if key != "report_narrative"
    }
    _publish_json(source.with_suffix(".json"), {**report, "research": research})
    draft = source.with_suffix(".commentary.md")
    if not draft.is_file() and (commentary := commentary_markdown(report)):
        _publish(draft, commentary.encode("utf-8"))
    target = source.with_suffix(".pdf")
    if not target.is_file():
        with source.open("rb") as stream:
            content = stream.read(MAX_MARKDOWN_BYTES + 1)
        _publish(target, render_pdf(content))
