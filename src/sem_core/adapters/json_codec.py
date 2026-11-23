"""The size-checked JSON boundary for requests and results."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import json
from typing import Any

import sympy as sp

from sem_core.domain import LimitError, SEMError


def decode_request(payload: bytes, *, max_bytes: int) -> dict[str, Any]:
    if len(payload) > max_bytes:
        raise LimitError("JSON configuration exceeds the size budget")
    data = json.loads(payload.decode("utf-8"), parse_constant=_invalid_constant)
    if not isinstance(data, dict):
        raise SEMError("expected a JSON configuration object")
    return data


def encode_response(value) -> str:
    return json.dumps(_json_value(value), ensure_ascii=False, indent=2, allow_nan=False)


def _invalid_constant(value: str):
    raise SEMError(f"invalid JSON constant: {value}")


def _json_value(value):
    if isinstance(value, sp.Basic):
        return sp.sstr(value)
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
