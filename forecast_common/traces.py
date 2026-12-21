from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import re
from typing import Any, Final

from forecast_common.validation import require_pos_int

TRACE_DATA_DIR: Final[str] = "data/traces"
SAFE_TRACE_FILENAME_RE: Final[re.Pattern[str]] = re.compile(
    r"^[a-z][a-z0-9_-]{0,63}--[a-z0-9_-]{1,96}\.json$"
)
SAFE_TRACE_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^data/traces/[a-z][a-z0-9_-]{0,63}--[a-z0-9_-]{1,96}\.json$"
)
_SECTION_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SLUG_INVALID_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

__all__ = [
    "SAFE_TRACE_FILENAME_RE", "SAFE_TRACE_PATH_RE", "TRACE_DATA_DIR",
    "build_trace_filename", "build_trace_path", "extract_trace_paths",
    "include_detail_tail", "round_kw", "trace_bucket_seconds",
    "trace_filename_from_path", "validate_trace_filename", "validate_trace_path",
]


def trace_bucket_seconds(horizon_seconds: int) -> int:
    hz = require_pos_int(horizon_seconds, "horizon_seconds")
    if hz <= 3600:
        return 3600
    if hz <= 7 * 86400:
        return 7200
    return 21600


def include_detail_tail(horizon_seconds: int) -> bool:
    return require_pos_int(horizon_seconds, "horizon_seconds") <= 3600


def round_kw(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"kW value must be finite or None, got {value!r}")
    num = float(value)
    rounded = round(num, 1) if abs(num) >= 100.0 else round(num, 2)
    return 0.0 if rounded == 0.0 else rounded


def validate_trace_filename(value: object) -> str:
    if not isinstance(value, str) or not SAFE_TRACE_FILENAME_RE.match(value):
        raise ValueError(f"Invalid trace filename: {value!r}")
    return value


def validate_trace_path(value: object) -> str:
    if not isinstance(value, str) or not SAFE_TRACE_PATH_RE.match(value):
        raise ValueError(f"Invalid trace path: {value!r}")
    return value


def trace_filename_from_path(trace_path: str) -> str:
    safe = validate_trace_path(trace_path)
    return safe[len(TRACE_DATA_DIR) + 1:]


def build_trace_filename(section_id: str, *parts: str) -> str:
    if not isinstance(section_id, str) or not _SECTION_ID_RE.match(section_id):
        raise ValueError(f"Invalid section_id for trace filename: {section_id!r}")
    cleaned = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
    if not cleaned:
        raise ValueError("build_trace_filename requires at least one non-empty part")
    raw_key = "\x1f".join(cleaned)
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:8]
    slug = _SLUG_INVALID_RE.sub("_", "_".join(cleaned).lower()).strip("_") or "trace"
    max_slug = 96 - len(digest) - 1
    trimmed = slug[:max_slug].rstrip("_") or "trace"
    return validate_trace_filename(f"{section_id}--{trimmed}-{digest}.json")


def build_trace_path(section_id: str, *parts: str) -> str:
    return f"{TRACE_DATA_DIR}/{build_trace_filename(section_id, *parts)}"


def extract_trace_paths(payload: Mapping[str, Any]) -> tuple[str, ...]:
    paths: list[str] = []
    seen: set[str] = set()
    for field_name in ("series", "traces"):
        items = payload.get(field_name)
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            raw = item.get("tracePath")
            if raw is None:
                continue
            safe = validate_trace_path(raw)
            if safe not in seen:
                seen.add(safe)
                paths.append(safe)
    return tuple(paths)
