"""Immutable result schemas and camelCase JSON codecs for `quality`.

User docs:
    Import these frozen dataclasses when consuming `quality` reports in Python
    (e.g., Phase 1b `status_page` collectors) or validating emitted JSON.

Maintainer docs:
    Leaf module of the `quality` DAG (stdlib-only). Every model validates
    invariants in `__post_init__`, rejects NaN/Inf/negative counts, and
    exposes symmetric `to_dict()` / `from_dict()` camelCase codecs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_MAX_FUNCTION_SLOC = 30
MAX_TOP_OFFENDERS = 10


class ViolationKind(StrEnum):
    """Canonical conformance violation categories gated by the ratchet."""

    IMPORT_CYCLE = "import_cycle"
    LAYER_VIOLATION = "layer_violation"
    DEEP_IMPORT = "deep_import"
    THIN_ENTRYPOINT = "thin_entrypoint"
    FUNCTION_TOO_LONG = "function_too_long"
    MOCK_IMPORT = "mock_import"
    STRAY_FAKE = "stray_fake"
    FAKE_MISSING_BOUNDARY = "fake_missing_boundary"
    MISSING_DOC_SECTION = "missing_doc_section"


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _req_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _req_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return out


def _req_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class Violation:
    """Single deterministic violation emitted by a conformance analyzer."""

    kind: ViolationKind
    path: str
    symbol: str
    line: int
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ViolationKind):
            raise ValueError(f"Invalid ViolationKind: {self.kind!r}")
        _req_str(self.path, "path")
        _req_str(self.symbol, "symbol")
        _req_int(self.line, "line", minimum=1)
        _req_str(self.detail, "detail")

    @property
    def key(self) -> str:
        """Line-independent ratchet identifier (`<kind>:<path>:<symbol>`)."""
        return f"{self.kind.value}:{self.path}:{self.symbol}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "path": self.path,
            "symbol": self.symbol,
            "line": self.line,
            "detail": self.detail,
            "key": self.key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Violation:
        return cls(
            kind=ViolationKind(str(data["kind"])),
            path=str(data["path"]),
            symbol=str(data["symbol"]),
            line=data["line"],
            detail=str(data["detail"]),
        )
