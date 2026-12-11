"""Walk-forward, train-and-verify, and Monte Carlo backtesting execution engine.

User docs:
    Call `run_walk_forward_candidate(...)` to evaluate direct, artifact, or
    trainable forecasters across leak-free walk-forward folds with optional
    persistence baseline pairing; `fit_and_save_final_model(...)` to fit,
    persist via `ForecasterStore`, and optionally sync final trained models to
    GCS via `ObjectStore`; and `run_monte_carlo_candidate(...)` for synthetic
    Monte Carlo stress trials. All outputs use immutable JSON-roundtrippable
    result dataclasses (`SavedArtifactRecord`, `FoldResult`,
    `SeriesModelResult`, `BacktestRunResult`).

Maintainer docs:
    Depends strictly on stdlib, `forecast_common`, public facades
    `forecast_data` and `forecasting`, and lower `backtesting` modules
    (`specs`, `splitter`, `staging`, `metrics`, `monte_carlo`)—never on
    `checkpoint` or `runner` (strict one-way DAG). Zero lookahead is enforced
    both for trainable folds (`as_of_utc == fold.train_as_of_utc`, clamped to
    `[fold.train_start_utc, fold.train_as_of_utc]`) and pre-trained artifacts
    (`manifest.trained_as_of_utc <= fold.first_eval_origin_utc`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from forecast_common.validation import (
    require_finite_float, require_non_empty_str, require_non_neg_int, validate_path_id,
)
from forecast_data import validate_5m_timestamp
from forecasting import require_aligned_span, validate_artifact_id

from backtesting.metrics import BacktestEvaluationSummary

_SAVED_ARTIFACT_REQ = frozenset(
    {"model_alias", "series_id", "horizon_seconds", "target_quantile", "artifact_id", "trained_as_of_utc"}
)
_SAVED_ARTIFACT_ALL = _SAVED_ARTIFACT_REQ | frozenset({"gcs_uri"})
_FOLD_RESULT_KEYS = frozenset(
    {"fold_index", "train_start_utc", "train_as_of_utc", "eval_start_utc", "eval_end_utc", "summary"}
)


def _require_quantile(value: object, field_name: str = "target_quantile") -> float:
    q = require_finite_float(value, field_name)
    if not (0.0 < q < 1.0):
        raise ValueError(f"{field_name} must be strictly in (0, 1), got {q!r}")
    return q


def _validate_gcs_uri(value: object, field_name: str = "gcs_uri") -> str:
    uri = require_non_empty_str(value, field_name, trimmed=True)
    if not uri.startswith("gs://") or not uri[5:].strip("/"):
        raise ValueError(f"{field_name} must be a valid gs://<bucket>/... URI, got {uri!r}")
    return uri


def _validate_keys(
    data: object, *, allowed: frozenset[str], required: frozenset[str], context: str
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = sorted(str(k) for k in keys - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {context}: {unknown}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required keys in {context}: {missing}")
    return data


@dataclass(frozen=True)
class SavedArtifactRecord:
    """Immutable metadata for a final trained model saved by `TRAIN_AND_VERIFY`."""

    model_alias: str
    series_id: str
    horizon_seconds: int
    target_quantile: float
    artifact_id: str
    trained_as_of_utc: int
    gcs_uri: str | None = None

    def __post_init__(self) -> None:
        validate_path_id(self.model_alias, "model_alias")
        require_non_empty_str(self.series_id, "series_id", trimmed=True)
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))
        validate_artifact_id(self.artifact_id)
        validate_5m_timestamp(self.trained_as_of_utc)
        if self.gcs_uri is not None:
            _validate_gcs_uri(self.gcs_uri, "gcs_uri")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_alias": self.model_alias, "series_id": self.series_id,
            "horizon_seconds": self.horizon_seconds, "target_quantile": self.target_quantile,
            "artifact_id": self.artifact_id, "trained_as_of_utc": self.trained_as_of_utc,
            "gcs_uri": self.gcs_uri,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SavedArtifactRecord:
        m = _validate_keys(data, allowed=_SAVED_ARTIFACT_ALL, required=_SAVED_ARTIFACT_REQ, context="SavedArtifactRecord")
        return cls(
            model_alias=m["model_alias"], series_id=m["series_id"], horizon_seconds=m["horizon_seconds"],
            target_quantile=m["target_quantile"], artifact_id=m["artifact_id"],
            trained_as_of_utc=m["trained_as_of_utc"], gcs_uri=m.get("gcs_uri"),
        )


@dataclass(frozen=True)
class FoldResult:
    """Immutable evaluation summary for one leak-free walk-forward fold."""

    fold_index: int
    train_start_utc: int
    train_as_of_utc: int
    eval_start_utc: int
    eval_end_utc: int
    summary: BacktestEvaluationSummary

    def __post_init__(self) -> None:
        require_non_neg_int(self.fold_index, "fold_index")
        for ts in (self.train_start_utc, self.train_as_of_utc, self.eval_start_utc, self.eval_end_utc):
            validate_5m_timestamp(ts)
        if not (self.train_start_utc <= self.train_as_of_utc < self.eval_start_utc < self.eval_end_utc):
            raise ValueError("Fold timestamps must satisfy train_start <= train_as_of < eval_start < eval_end")
        if not isinstance(self.summary, BacktestEvaluationSummary):
            raise ValueError(f"summary must be BacktestEvaluationSummary, got {self.summary!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_index": self.fold_index, "train_start_utc": self.train_start_utc,
            "train_as_of_utc": self.train_as_of_utc, "eval_start_utc": self.eval_start_utc,
            "eval_end_utc": self.eval_end_utc, "summary": self.summary.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FoldResult:
        m = _validate_keys(data, allowed=_FOLD_RESULT_KEYS, required=_FOLD_RESULT_KEYS, context="FoldResult")
        return cls(
            fold_index=m["fold_index"], train_start_utc=m["train_start_utc"],
            train_as_of_utc=m["train_as_of_utc"], eval_start_utc=m["eval_start_utc"],
            eval_end_utc=m["eval_end_utc"], summary=BacktestEvaluationSummary.from_dict(m["summary"]),
        )
