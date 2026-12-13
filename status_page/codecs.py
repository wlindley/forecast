from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

_SECTION_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def validate_section_id(section_id: str) -> str:
    if not isinstance(section_id, str) or not _SECTION_ID_RE.match(section_id):
        raise ValueError(f"Invalid section_id: {section_id!r}")
    return section_id


def validate_hex_sha(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX_SHA_RE.match(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed reading {label} at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{label} at {path} must be a JSON object")
    return raw


def freeze_json(value: Any, path: str = "root") -> Any:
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
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def freeze_json_object(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    frozen: Mapping[str, Any] = freeze_json(value, field_name)
    return frozen


def canonical_json(obj: Any) -> str:
    frozen = freeze_json(obj)
    return json.dumps(thaw_json(frozen), sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_content_hash(obj: Mapping[str, Any]) -> str:
    if not isinstance(obj, Mapping):
        raise ValueError("content hash input must be a JSON object")
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
