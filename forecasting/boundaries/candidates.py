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

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
    require_pos_int,
    validate_path_id,
    validate_sha256_hex,
)
from forecast_data import validate_5m_timestamp, validate_identifier
from forecasting.boundaries.stores import ParamValue, normalize_params, validate_forecaster_id
from forecasting.models import require_aligned_span, require_quantile, require_version, validate_artifact_id

CANDIDATE_REGISTRY_SCHEMA_VERSION: Final[int] = 1
CANDIDATE_REGISTRY_FILENAME: Final[str] = "candidates.json"
CANDIDATE_RUN_MODES: Final[frozenset[str]] = frozenset({"verify", "train_and_verify"})
CandidateIdentityKey = tuple[str, str, tuple[tuple[str, ParamValue], ...], str | None]

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SCORE_KEYS = frozenset({
    "series_id", "evaluated_slots", "total_slots", "normalized_pinball_pct",
    "abstention_rate_pct", "mean_pinball_kw", "coverage_pct", "pinball_skill_score",
})
_RECORD_KEYS = frozenset({
    "forecaster_id", "model_name", "model_version", "params", "artifact_id",
    "artifact_gcs_uri", "horizon_seconds", "target_quantile", "run_id", "run_mode",
    "spec_sha256", "subset_start_utc", "subset_end_utc", "evaluated_at_utc", "series_scores",
})
_REGISTRY_KEYS = frozenset({"schema_version", "updated_at_utc", "candidates"})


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


def _normalize_scores(raw: object) -> tuple[CandidateSeriesScore, ...]:
    if not isinstance(raw, tuple) or not raw:
        raise ValueError("series_scores must be a non-empty tuple of CandidateSeriesScore")
    seen: set[str] = set()
    items: list[CandidateSeriesScore] = []
    for item in raw:
        if not isinstance(item, CandidateSeriesScore):
            raise ValueError(f"series_scores entries must be CandidateSeriesScore, got {type(item).__name__}")
        if item.series_id in seen:
            raise ValueError(f"Duplicate series_id in series_scores: {item.series_id!r}")
        seen.add(item.series_id)
        items.append(item)
    items.sort(key=lambda s: s.series_id)
    return tuple(items)


def _record_sort_key(rec: CandidateRecord) -> tuple[str, str, str, str, str]:
    return (
        rec.model_name, rec.model_version, rec.artifact_id or "",
        rec.forecaster_id, json.dumps(rec.params_dict, sort_keys=True),
    )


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


@dataclass(frozen=True)
class CandidateRecord:
    """Verified walk-forward candidate entry eligible for weekly auto-promotion."""

    forecaster_id: str
    model_name: str
    model_version: str
    params: tuple[tuple[str, ParamValue], ...]
    artifact_id: str | None
    artifact_gcs_uri: str | None
    horizon_seconds: int
    target_quantile: float
    run_id: str
    run_mode: str
    spec_sha256: str
    subset_start_utc: int
    subset_end_utc: int
    evaluated_at_utc: int
    series_scores: tuple[CandidateSeriesScore, ...]

    def __post_init__(self) -> None:
        validate_forecaster_id(self.forecaster_id)
        validate_identifier(self.model_name, "model_name")
        require_version(self.model_version, "model_version")
        object.__setattr__(self, "params", normalize_params(self.params))
        if self.artifact_id is not None:
            validate_artifact_id(self.artifact_id)
        if self.artifact_gcs_uri is not None:
            if self.artifact_id is None:
                raise ValueError("artifact_gcs_uri requires artifact_id to be set")
            object.__setattr__(self, "artifact_gcs_uri", validate_gcs_uri(self.artifact_gcs_uri, "artifact_gcs_uri"))
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", require_quantile(self.target_quantile))
        validate_path_id(self.run_id, "run_id", max_len=128)
        if not isinstance(self.run_mode, str) or self.run_mode not in CANDIDATE_RUN_MODES:
            raise ValueError(f"run_mode must be one of {sorted(CANDIDATE_RUN_MODES)}, got {self.run_mode!r}")
        validate_sha256_hex(self.spec_sha256, "spec_sha256")
        if validate_5m_timestamp(self.subset_start_utc) >= validate_5m_timestamp(self.subset_end_utc):
            raise ValueError("subset_start_utc must be strictly before subset_end_utc")
        require_non_neg_int(self.evaluated_at_utc, "evaluated_at_utc")
        object.__setattr__(self, "series_scores", _normalize_scores(self.series_scores))

    @property
    def identity_key(self) -> CandidateIdentityKey:
        return (self.model_name, self.model_version, self.params, self.artifact_id)

    @property
    def params_dict(self) -> dict[str, ParamValue]:
        return dict(self.params)

    @property
    def scores_by_series(self) -> dict[str, CandidateSeriesScore]:
        return {score.series_id: score for score in self.series_scores}

    def canonical_mean_normalized_pinball_pct(self, required_series_ids: Sequence[str]) -> float | None:
        """Equal-weighted mean `normalized_pinball_pct` across `required_series_ids`, or `None` if incomplete."""
        if not required_series_ids:
            return None
        by_series = self.scores_by_series
        values: list[float] = []
        for sid in required_series_ids:
            score = by_series.get(sid)
            if score is None or score.normalized_pinball_pct is None:
                return None
            values.append(score.normalized_pinball_pct)
        return sum(values) / len(values)

    def to_dict(self) -> dict[str, object]:
        return {
            "forecaster_id": self.forecaster_id, "model_name": self.model_name,
            "model_version": self.model_version, "params": self.params_dict,
            "artifact_id": self.artifact_id, "artifact_gcs_uri": self.artifact_gcs_uri,
            "horizon_seconds": self.horizon_seconds, "target_quantile": self.target_quantile,
            "run_id": self.run_id, "run_mode": self.run_mode, "spec_sha256": self.spec_sha256,
            "subset_start_utc": self.subset_start_utc, "subset_end_utc": self.subset_end_utc,
            "evaluated_at_utc": self.evaluated_at_utc,
            "series_scores": [s.to_dict() for s in self.series_scores],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CandidateRecord:
        d = _require_mapping_keys(data, _RECORD_KEYS, _RECORD_KEYS, "CandidateRecord")
        raw_params, raw_scores = d["params"], d["series_scores"]
        if not isinstance(raw_params, Mapping):
            raise ValueError(f"params must be a mapping, got {type(raw_params).__name__}")
        if not isinstance(raw_scores, list):
            raise ValueError(f"series_scores must be a list, got {type(raw_scores).__name__}")
        return cls(
            forecaster_id=d["forecaster_id"], model_name=d["model_name"], model_version=d["model_version"],  # type: ignore[arg-type]
            params=tuple(raw_params.items()), artifact_id=d["artifact_id"], artifact_gcs_uri=d["artifact_gcs_uri"],  # type: ignore[arg-type]
            horizon_seconds=d["horizon_seconds"], target_quantile=d["target_quantile"], run_id=d["run_id"],  # type: ignore[arg-type]
            run_mode=d["run_mode"], spec_sha256=d["spec_sha256"], subset_start_utc=d["subset_start_utc"],  # type: ignore[arg-type]
            subset_end_utc=d["subset_end_utc"], evaluated_at_utc=d["evaluated_at_utc"],  # type: ignore[arg-type]
            series_scores=tuple(CandidateSeriesScore.from_dict(item) for item in raw_scores),
        )


@dataclass(frozen=True)
class CandidateRegistry:
    """Deterministic collection of unique `CandidateRecord` entries persisted in GCS."""

    schema_version: int = CANDIDATE_REGISTRY_SCHEMA_VERSION
    updated_at_utc: int = 0
    candidates: tuple[CandidateRecord, ...] = ()

    def __post_init__(self) -> None:
        ver = require_pos_int(self.schema_version, "schema_version")
        if ver != CANDIDATE_REGISTRY_SCHEMA_VERSION:
            raise ValueError(f"Unsupported candidate registry schema_version: {ver!r}")
        require_non_neg_int(self.updated_at_utc, "updated_at_utc")
        if not isinstance(self.candidates, tuple):
            raise ValueError(f"candidates must be a tuple, got {type(self.candidates).__name__}")
        seen: set[CandidateIdentityKey] = set()
        for item in self.candidates:
            if not isinstance(item, CandidateRecord):
                raise ValueError(f"candidates entries must be CandidateRecord, got {type(item).__name__}")
            if item.identity_key in seen:
                raise ValueError(f"Duplicate candidate identity_key: {item.identity_key!r}")
            seen.add(item.identity_key)
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates, key=_record_sort_key)))

    def upsert(self, incoming: Sequence[CandidateRecord], *, updated_at_utc: int) -> CandidateRegistry:
        """Return a new registry merging `incoming` by `identity_key` (newer `evaluated_at_utc` wins)."""
        ts = require_non_neg_int(updated_at_utc, "updated_at_utc")
        merged = {cand.identity_key: cand for cand in self.candidates}
        for cand in incoming:
            if not isinstance(cand, CandidateRecord):
                raise ValueError(f"incoming entries must be CandidateRecord, got {type(cand).__name__}")
            existing = merged.get(cand.identity_key)
            if existing is None or cand.evaluated_at_utc >= existing.evaluated_at_utc:
                merged[cand.identity_key] = cand
        return CandidateRegistry(updated_at_utc=ts, candidates=tuple(merged.values()))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "updated_at_utc": self.updated_at_utc,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CandidateRegistry:
        d = _require_mapping_keys(data, _REGISTRY_KEYS, _REGISTRY_KEYS, "CandidateRegistry")
        raw_cands = d["candidates"]
        if not isinstance(raw_cands, list):
            raise ValueError(f"candidates must be a list, got {type(raw_cands).__name__}")
        return cls(
            schema_version=d["schema_version"], updated_at_utc=d["updated_at_utc"],  # type: ignore[arg-type]
            candidates=tuple(CandidateRecord.from_dict(item) for item in raw_cands),
        )

    @classmethod
    def from_json(cls, raw: str) -> CandidateRegistry:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed candidate registry JSON: {exc}") from exc
        return cls.from_dict(parsed)


class CandidateRegistryStore(ABC):
    """Persistence boundary for reading and updating the shared candidate registry."""

    @abstractmethod
    def load(self) -> CandidateRegistry | None: ...

    @abstractmethod
    def save(self, registry: CandidateRegistry) -> str: ...
