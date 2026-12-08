"""Strict input validators shared across repository packages.

User docs:
    Import `require_non_empty_str`, `require_non_neg_int`, `require_pos_int`,
    `require_finite_float`, `require_timezone`, `validate_sha256_hex`, and
    `validate_path_id` to fail fast with consistent `ValueError` diagnostics
    at dataclass `__post_init__` and CLI boundaries.

Maintainer docs:
    Mutually independent stdlib-only leaf module in `forecast_common`. Numeric
    validators explicitly reject `bool` because `isinstance(True, int)` is true
    in Python.
"""
from __future__ import annotations

import math
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PATH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def require_non_empty_str(value: object, field_name: str, *, trimmed: bool = False) -> str:
    """Validate that `value` is a non-empty (optionally trimmed) `str`."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    if trimmed and value != value.strip():
        raise ValueError(f"{field_name} must be a non-empty trimmed string, got {value!r}")
    return value


def require_non_neg_int(value: object, field_name: str) -> int:
    """Validate that `value` is a non-negative `int` (rejecting `bool`)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative int, got {value!r}")
    return value


def require_pos_int(value: object, field_name: str) -> int:
    """Validate that `value` is a strictly positive `int` (rejecting `bool`)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive int, got {value!r}")
    return value


def require_finite_float(value: object, field_name: str) -> float:
    """Validate that `value` is a finite numeric value (rejecting `bool`/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


def require_timezone(value: object, field_name: str = "timezone") -> str:
    """Validate an IANA timezone name loadable by `zoneinfo.ZoneInfo`."""
    tz = require_non_empty_str(value, field_name, trimmed=True)
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid IANA {field_name}: {tz!r}") from exc
    return tz


def validate_sha256_hex(value: object, field_name: str = "sha256") -> str:
    """Validate a 64-character lowercase SHA-256 hexadecimal digest."""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{field_name} must be 64 lowercase hex chars, got {value!r}")
    return value


def validate_path_id(value: object, field_name: str, *, max_len: int = 63) -> str:
    """Validate a path-safe identifier (alphanumeric start, no `/`, `\\`, or `..`)."""
    require_pos_int(max_len, "max_len")
    if (
        not isinstance(value, str)
        or len(value) > max_len
        or ".." in value
        or not _PATH_ID_RE.match(value)
    ):
        raise ValueError(
            f"{field_name} must be a path-safe identifier (<= {max_len} chars, no '..'), got {value!r}"
        )
    return value
