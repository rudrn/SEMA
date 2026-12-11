import hashlib
import json
import os
import re
import unicodedata
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from .pdf import MAX_MARKDOWN_BYTES, render_pdf, render_typst
from .renderer import markdown


def _equation_identity(report: dict) -> tuple[str, str]:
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
    return label, digest


def report_path(
    directory: Path, report: dict, extension: Literal["pdf", "typ"] = "pdf"
) -> Path:
    name = _slug(report["input"]["equation"].get("name") or "")
    if name:
        return directory / f"{name}.{extension}"
    label, digest = _equation_identity(report)
    return directory / f"{label}--{digest}.{extension}"


def archive_path(
    directory: Path, run_id: str, extension: Literal["md", "typ", "pdf", "json"]
) -> Path:
    return directory / f"{UUID(run_id)}.{extension}"


def _slug(label: str) -> str:
    normalized = unicodedata.normalize("NFKC", label).casefold()
    return re.sub(r"[\W_]+", "-", normalized).strip("-")[:48].rstrip("-")


def _publish(target: Path, content: bytes, *, replace: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=target.parent, prefix=".report-", delete=False)
    try:
        with temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        if replace:
            os.replace(temp.name, target)
        else:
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


def save_reports(
    directory: Path, archive: Path, report: dict, *, publish_latest: bool = True
) -> None:
    run_id = report["id"]
    source = archive_path(archive, run_id, "md")
    typst_source = archive_path(archive, run_id, "typ")
    target = archive_path(archive, run_id, "pdf")
    label, digest = _equation_identity(report)
    legacy = directory / f"{label}--{digest}" / f"{label}--{run_id}.pdf"
    if not source.is_file():
        older_source = directory / ".runs" / source.name
        if not older_source.is_file():
            older_source = legacy.with_suffix(".md")
        content = (
            older_source.read_bytes()
            if older_source.is_file()
            else markdown(report).encode("utf-8")
        )
        _publish(source, content)
    if not typst_source.is_file():
        with source.open("rb") as stream:
            markdown_source = stream.read(MAX_MARKDOWN_BYTES + 1)
        _publish(typst_source, render_typst(markdown_source))
    if not target.is_file():
        if legacy.is_file():
            _publish(target, legacy.read_bytes())
        else:
            _publish(target, render_pdf(typst_source.read_bytes()))
    _publish_json(source.with_suffix(".json"), report)
    if publish_latest:
        _publish(
            report_path(directory, report, "typ"),
            typst_source.read_bytes(),
            replace=True,
        )
        _publish(report_path(directory, report), target.read_bytes(), replace=True)


def load_report(path: Path) -> dict:
    row = json.loads(path.read_bytes())
    if not isinstance(row, dict):
        raise ValueError("report JSON must contain an object")
    return row


def read_published_report(directory: Path, archive: Path, run_id: str) -> dict | None:
    identity = UUID(run_id)
    current = archive_path(archive, run_id, "json")
    older = directory / ".runs" / current.name
    for path in chain((current, older), directory.glob(f"*/*--{identity}.json")):
        try:
            row = load_report(path)
        except (FileNotFoundError, ValueError):
            continue
        if row.get("id") == run_id and row.get("finished_at") and "events" in row:
            return row
    return None
