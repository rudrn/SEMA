"""Build a standalone Typst document and compile it locally."""

import os
import subprocess
import sys
from importlib.resources import files
from tempfile import TemporaryDirectory

from sema.templating import TEMPLATE_ROOT

MAX_MARKDOWN_BYTES = 16 * 1024 * 1024
EXPORT_TIMEOUT_SECONDS = 240


class PDFExportError(RuntimeError):
    """A local PDF conversion failed."""


def _convert(command: list[str], content: bytes, timeout: int) -> bytes:
    environment = {
        key: os.environ[key]
        for key in (
            "PATH",
            "LANG",
            "LC_ALL",
            "SYSTEMROOT",
            "WINDIR",
            "TMPDIR",
        )
        if key in os.environ
    }
    try:
        result = subprocess.run(
            command,
            input=content,
            capture_output=True,
            check=True,
            timeout=timeout,
            env=environment,
        )
    except subprocess.TimeoutExpired:
        raise PDFExportError(f"PDF converter exceeded {timeout} seconds") from None
    except (OSError, subprocess.CalledProcessError):
        raise PDFExportError(
            f"PDF converter failed: {os.path.basename(command[0])}"
        ) from None
    return result.stdout


def render_typst(content: bytes) -> bytes:
    if len(content) > MAX_MARKDOWN_BYTES:
        raise PDFExportError("Markdown report exceeds the PDF size limit")
    executable = "pandoc.exe" if os.name == "nt" else "pandoc"
    pandoc = str(files("pypandoc").joinpath("files", executable))
    body = _convert(
        [
            pandoc,
            "--sandbox",
            "--from=commonmark+tex_math_dollars+pipe_tables-raw_html",
            "--to=typst",
            "--wrap=none",
        ],
        content,
        timeout=EXPORT_TIMEOUT_SECONDS,
    )
    style = (TEMPLATE_ROOT / "report" / "page.typ").read_bytes()
    return style + body


def render_pdf(source: bytes) -> bytes:
    pdf = _convert(
        [sys.executable, "-m", "sema.reporting.pdf"],
        source,
        timeout=EXPORT_TIMEOUT_SECONDS,
    )
    if not pdf.startswith(b"%PDF-"):
        raise PDFExportError("Typst returned an invalid PDF")
    return pdf


def main() -> None:
    import typst

    document = {"main.typ": sys.stdin.buffer.read()}
    with TemporaryDirectory(prefix="sema-pdf-") as root:
        result = typst.compile(
            document, root=root, format="pdf", ignore_system_fonts=True, timestamp=0
        )
    sys.stdout.buffer.write(result)


if __name__ == "__main__":
    main()
