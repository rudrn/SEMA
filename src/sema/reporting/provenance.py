"""Source and dependency identity recorded when the scheduler starts."""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from sema.templating import TEMPLATE_ROOT

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _git(root: Path, *arguments: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *arguments],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_provenance() -> dict[str, str | bool | None]:
    root = PACKAGE_ROOT.parent.parent
    in_checkout = (root / ".git").exists()
    files = {
        "sema/" + path.relative_to(PACKAGE_ROOT).as_posix(): path
        for path in PACKAGE_ROOT.rglob("*.py")
    }
    files.update(
        {
            "templates/" + path.relative_to(TEMPLATE_ROOT).as_posix(): path
            for path in TEMPLATE_ROOT.rglob("*")
            if path.suffix in {".typ", ".j2"}
        }
    )
    if in_checkout:
        paths = [
            root / "pyproject.toml",
            root / "uv.lock",
            *(root / "bin").glob("*.py"),
        ]
        files.update(
            {
                path.relative_to(root).as_posix(): path
                for path in paths
                if path.is_file()
            }
        )
    fingerprint = hashlib.sha256()
    for name, path in sorted(files.items()):
        fingerprint.update(
            name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
        )

    commit = _git(root, "rev-parse", "HEAD") if in_checkout else None
    changes = (
        _git(
            root,
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "src/sema",
            "templates",
            "bin",
            "pyproject.toml",
            "uv.lock",
        )
        if commit
        else None
    )
    return {
        "git_commit": commit,
        "checkout_modified": bool(changes) if changes is not None else None,
        "source_sha256": fingerprint.hexdigest(),
        "sema": version("sema"),
        "python": platform.python_version(),
        "sympy": version("sympy"),
    }
