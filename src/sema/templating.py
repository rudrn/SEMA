from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_PACKAGE_DIR = Path(__file__).resolve().parent
_BUNDLED_TEMPLATES = _PACKAGE_DIR / "templates"
TEMPLATE_ROOT = (
    _BUNDLED_TEMPLATES
    if _BUNDLED_TEMPLATES.is_dir()
    else _PACKAGE_DIR.parents[1] / "templates"
)

templates = Environment(
    loader=FileSystemLoader(TEMPLATE_ROOT),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)
