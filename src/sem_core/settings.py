"""Read and validate deployment settings at the application entry point."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from os import environ
import sys

from sem_core.domain import LimitError, Limits, SEMError


@dataclass(frozen=True)
class Settings:
    default_limits: Limits = Limits()
    max_request_bytes: int = 262_144
    enforced_limits: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if type(self.max_request_bytes) is not int or not 0 < self.max_request_bytes < sys.maxsize:
            raise SEMError("SEM_MAX_REQUEST_BYTES must be a positive integer smaller than sys.maxsize")

    def limits_for(self, overrides: Mapping[str, object]) -> Limits:
        if not isinstance(overrides, Mapping):
            raise SEMError("limits must be an object")
        limits = replace(self.default_limits, **overrides)
        for name in sorted(self.enforced_limits):
            ceiling = getattr(self.default_limits, name)
            if getattr(limits, name) > ceiling:
                raise LimitError(f"limits.{name} exceeds the configured maximum of {ceiling}")
        return limits


def load_settings(environment: Mapping[str, str] | None = None) -> Settings:
    """Use the process environment unless an explicit mapping is provided."""
    environment = environ if environment is None else environment
    overrides = {}
    for field in fields(Limits):
        key = f"SEM_{field.name.upper()}"
        if key in environment:
            parse = float if field.name == "timeout_seconds" else int
            overrides[field.name] = _number(environment[key], key, parse)
    defaults = Settings()
    max_request_bytes = defaults.max_request_bytes
    if "SEM_MAX_REQUEST_BYTES" in environment:
        max_request_bytes = _number(environment["SEM_MAX_REQUEST_BYTES"], "SEM_MAX_REQUEST_BYTES", int)
    # Only explicitly configured defaults also cap per-request overrides.
    return Settings(replace(defaults.default_limits, **overrides), max_request_bytes, frozenset(overrides))


def _number(value: str, key: str, parse):
    try:
        return parse(value)
    except ValueError as exc:
        raise SEMError(f"{key} has an invalid numeric value") from exc
