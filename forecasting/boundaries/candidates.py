"""Immutable GCS candidate registry schema, URI helpers, and storage boundary ABC.

User docs:
    Construct validated `CandidateSeriesScore`, `CandidateRecord`, and
    `CandidateRegistry` records, derive the shared backtest artifact prefix via
    `derive_artifact_bucket_uri`, and program against `CandidateRegistryStore`.

Maintainer docs:
    Depends only on stdlib, `forecast_common.validation`, `forecast_data`,
    `forecasting.models`, and `forecasting.boundaries.stores` (zero GCS CLI,
    SQLite, or DuckDB imports). Every dataclass validates invariants at
    construction and rejects unknown keys on deserialization.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)

CANDIDATE_REGISTRY_SCHEMA_VERSION: Final[int] = 1
CANDIDATE_REGISTRY_FILENAME: Final[str] = "candidates.json"
CANDIDATE_RUN_MODES: Final[frozenset[str]] = frozenset({"verify", "train_and_verify"})

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SCORE_KEYS = frozenset({
    "series_id", "evaluated_slots", "total_slots", "normalized_pinball_pct",
    "abstention_rate_pct", "mean_pinball_kw", "coverage_pct", "pinball_skill_score",
})


def validate_gcs_uri(uri: object, field_name: str = "gcs_uri") -> str:
    """Validate and normalize a `gs://<bucket>[/prefix]` URI without trailing slashes."""
    if not isinstance(uri, str) or not uri.startswith("gs://") or any(ch.isspace() for ch in uri):
        raise ValueError(f"{field_name} must be a valid gs:// URI without whitespace, got {uri!r}")
    rest = uri[5:].rstrip("/")
    parts = rest.split("/") if rest else []
    if not parts or not _BUCKET_RE.match(parts[0]):
        raise ValueError(f"Invalid GCS bucket name in {field_name}: {uri!r}")
    if any(seg in ("", ".", "..") or not _SEGMENT_RE.match(seg) for seg in parts[1:]):
        raise ValueError(f"Invalid GCS prefix segments in {field_name}: {uri!r}")
    return f"gs://{'/'.join(parts)}"


def derive_artifact_bucket_uri(bucket_uri: object) -> str:
    """Derive `gs://<bucket>[/prefix]/backtest-artifacts` idempotently (matching `lib.sh`)."""
    normalized = validate_gcs_uri(bucket_uri, "bucket_uri")
    return normalized if normalized.endswith("/backtest-artifacts") else f"{normalized}/backtest-artifacts"


def _require_mapping_keys(data: object, allowed: frozenset[str], required: frozenset[str], name: str) -> Mapping[str, object]:
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping for {name}, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = keys - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {name}: {sorted(unknown)!r}")
    missing = required - keys
    if missing:
        raise ValueError(f"Missing required keys in {name}: {sorted(missing)!r}")
    return data


def _opt_float(value: object, field: str, *, lo: float | None = None, hi: float | None = None) -> float | None:
    if value is None:
        return None
    num = require_finite_float(value, field)
    if lo is not None and num < lo:
        raise ValueError(f"{field} must be >= {lo}, got {num!r}")
    if hi is not None and num > hi:
        raise ValueError(f"{field} must be <= {hi}, got {num!r}")
    return num


@dataclass(frozen=True)
class CandidateSeriesScore:
    """Verified walk-forward score summary for one series in a candidate record."""

    series_id: str
    evaluated_slots: int
    total_slots: int
    normalized_pinball_pct: float | None
    abstention_rate_pct: float | None
    mean_pinball_kw: float | None = None
    coverage_pct: float | None = None
    pinball_skill_score: float | None = None

    def __post_init__(self) -> None:
        require_non_empty_str(self.series_id, "series_id", trimmed=True)
        ev = require_non_neg_int(self.evaluated_slots, "evaluated_slots")
        tot = require_non_neg_int(self.total_slots, "total_slots")
        if ev > tot:
            raise ValueError(f"evaluated_slots ({ev}) cannot exceed total_slots ({tot})")
        object.__setattr__(self, "normalized_pinball_pct", _opt_float(self.normalized_pinball_pct, "normalized_pinball_pct", lo=0.0))
        object.__setattr__(self, "abstention_rate_pct", _opt_float(self.abstention_rate_pct, "abstention_rate_pct", lo=0.0, hi=100.0))
        object.__setattr__(self, "mean_pinball_kw", _opt_float(self.mean_pinball_kw, "mean_pinball_kw", lo=0.0))
        object.__setattr__(self, "coverage_pct", _opt_float(self.coverage_pct, "coverage_pct", lo=0.0, hi=100.0))
        object.__setattr__(self, "pinball_skill_score", _opt_float(self.pinball_skill_score, "pinball_skill_score"))

    def to_dict(self) -> dict[str, object]:
        return {
            "series_id": self.series_id, "evaluated_slots": self.evaluated_slots,
            "total_slots": self.total_slots, "normalized_pinball_pct": self.normalized_pinball_pct,
            "abstention_rate_pct": self.abstention_rate_pct, "mean_pinball_kw": self.mean_pinball_kw,
            "coverage_pct": self.coverage_pct, "pinball_skill_score": self.pinball_skill_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CandidateSeriesScore:
        req = frozenset({"series_id", "evaluated_slots", "total_slots", "normalized_pinball_pct", "abstention_rate_pct"})
        d = _require_mapping_keys(data, _SCORE_KEYS, req, "CandidateSeriesScore")
        return cls(
            series_id=d["series_id"], evaluated_slots=d["evaluated_slots"], total_slots=d["total_slots"],  # type: ignore[arg-type]
            normalized_pinball_pct=d["normalized_pinball_pct"], abstention_rate_pct=d["abstention_rate_pct"],  # type: ignore[arg-type]
            mean_pinball_kw=d.get("mean_pinball_kw"), coverage_pct=d.get("coverage_pct"),  # type: ignore[arg-type]
            pinball_skill_score=d.get("pinball_skill_score"),  # type: ignore[arg-type]
        )
