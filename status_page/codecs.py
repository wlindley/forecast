"""Validation, UTC timestamp codecs, JSON freezing, and SHA-256 hashing helpers.

User docs:
    Provides deterministic canonical JSON serialization and strict input
    validation used by `status_page.models` to guarantee public-safe,
    reproducible status-page payloads.

Maintainer docs:
    Leaf module of `status_page` (stdlib-only, zero sibling imports).
    Nested JSON containers are frozen recursively into `MappingProxyType` and
    `tuple` instances so caller mutations never corrupt domain objects.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any

_SECTION_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_section_id(section_id: str) -> str:
    """Validate a safe lowercase slug suitable for filenames and URL hashes."""
    if not isinstance(section_id, str) or not _SECTION_ID_RE.match(section_id):
        raise ValueError(f"Invalid section_id: {section_id!r}")
    return section_id


def validate_hex_sha(value: str, field_name: str) -> str:
    """Validate a 7..40 character lowercase hexadecimal git SHA."""
    if not isinstance(value, str) or not _HEX_SHA_RE.match(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


def validate_sha256_hex(value: str, field_name: str) -> str:
    """Validate a 64-character lowercase SHA-256 hex digest."""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


def require_non_empty_str(value: str, field_name: str) -> str:
    """Validate that `value` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def require_utc(dt: datetime, field_name: str) -> datetime:
    """Reject naive datetimes and normalize timezone-aware datetimes to UTC."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC (`...Z`)."""
    return require_utc(dt, "timestamp").isoformat().replace("+00:00", "Z")


def parse_iso_utc(value: str, field_name: str) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp string into UTC."""
    require_non_empty_str(value, field_name)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {field_name}: {value!r}") from exc
    return require_utc(parsed, field_name)


def freeze_json(value: Any, path: str = "root") -> Any:
    """Validate strict JSON compatibility and freeze containers recursively."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string JSON object key at {path}: {key!r}")
            frozen[key] = freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item, f"{path}[{idx}]") for idx, item in enumerate(value))
    raise ValueError(f"Unsupported JSON value at {path}: {type(value).__name__}")


def thaw_json(value: Any) -> Any:
    """Convert frozen JSON containers back into plain dicts/lists for `json.dumps`."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def freeze_json_object(value: Any, field_name: str) -> Mapping[str, Any]:
    """Validate and freeze a JSON object (string-keyed mapping)."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    frozen: Mapping[str, Any] = freeze_json(value, field_name)
    return frozen


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible value into deterministic compact UTF-8 JSON."""
    frozen = freeze_json(obj)
    return json.dumps(thaw_json(frozen), sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_content_hash(obj: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON."""
    if not isinstance(obj, Mapping):
        raise ValueError("content hash input must be a JSON object")
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
