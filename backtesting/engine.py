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
    require_finite_float, require_non_empty_str, require_non_neg_int,
    validate_path_id, validate_sha256_hex,
)
from forecast_data import validate_5m_timestamp, validate_identifier
from forecasting import SeriesRef, require_aligned_span, validate_artifact_id

from backtesting.metrics import BacktestEvaluationSummary, TrialDistributionSummary
from backtesting.specs import ExperimentSpec, ModelKind

_SAVED_ARTIFACT_REQ = frozenset(
    {"model_alias", "series_id", "horizon_seconds", "target_quantile", "artifact_id", "trained_as_of_utc"}
)
_SAVED_ARTIFACT_ALL = _SAVED_ARTIFACT_REQ | frozenset({"gcs_uri"})
_FOLD_RESULT_KEYS = frozenset(
    {"fold_index", "train_start_utc", "train_as_of_utc", "eval_start_utc", "eval_end_utc", "summary"}
)
_SERIES_MODEL_REQ = frozenset(
    {"model_alias", "model_name", "model_version", "model_kind", "series", "horizon_seconds", "target_quantile", "overall"}
)
_SERIES_MODEL_ALL = _SERIES_MODEL_REQ | frozenset({"folds", "monte_carlo", "saved_artifact"})
_RUN_RESULT_REQ = frozenset({"run_id", "spec", "spec_sha256", "started_utc", "completed_utc", "results"})
_RUN_RESULT_ALL = _RUN_RESULT_REQ | frozenset({"predictions_path"})
_SERIES_REF_KEYS = frozenset({"source", "level", "key", "cohort_before_utc"})
_SERIES_REF_REQ = frozenset({"source", "level"})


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


def _parse_series_ref(raw: object) -> SeriesRef:
    return SeriesRef.from_dict(_validate_keys(raw, allowed=_SERIES_REF_KEYS, required=_SERIES_REF_REQ, context="SeriesRef"))


def _parse_model_kind(raw: object) -> ModelKind:
    if isinstance(raw, ModelKind):
        return raw
    if isinstance(raw, str):
        try:
            return ModelKind(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid model_kind: {raw!r}") from exc
    raise ValueError(f"model_kind must be ModelKind or str, got {raw!r}")


def _validate_folds(folds: object) -> tuple[FoldResult, ...]:
    if not isinstance(folds, tuple):
        raise ValueError(f"folds must be a tuple of FoldResult, got {folds!r}")
    prev_idx = -1
    for item in folds:
        if not isinstance(item, FoldResult):
            raise ValueError(f"folds entries must be FoldResult, got {item!r}")
        if item.fold_index <= prev_idx:
            raise ValueError(f"folds must have strictly ascending fold_index: {prev_idx} -> {item.fold_index}")
        prev_idx = item.fold_index
    return folds


@dataclass(frozen=True)
class SeriesModelResult:
    """Immutable backtest outcome for one `(model, series, horizon, quantile)` slice."""

    model_alias: str
    model_name: str
    model_version: str
    model_kind: ModelKind
    series: SeriesRef
    horizon_seconds: int
    target_quantile: float
    overall: BacktestEvaluationSummary
    folds: tuple[FoldResult, ...] = ()
    monte_carlo: TrialDistributionSummary | None = None
    saved_artifact: SavedArtifactRecord | None = None

    def __post_init__(self) -> None:
        validate_path_id(self.model_alias, "model_alias")
        validate_identifier(self.model_name, "model_name")
        require_non_empty_str(self.model_version, "model_version", trimmed=True)
        if not isinstance(self.model_kind, ModelKind):
            raise ValueError(f"model_kind must be ModelKind, got {self.model_kind!r}")
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))
        if not isinstance(self.overall, BacktestEvaluationSummary):
            raise ValueError(f"overall must be BacktestEvaluationSummary, got {self.overall!r}")
        _validate_folds(self.folds)
        if self.monte_carlo is not None and not isinstance(self.monte_carlo, TrialDistributionSummary):
            raise ValueError(f"monte_carlo must be TrialDistributionSummary or None, got {self.monte_carlo!r}")
        if self.saved_artifact is not None and not isinstance(self.saved_artifact, SavedArtifactRecord):
            raise ValueError(f"saved_artifact must be SavedArtifactRecord or None, got {self.saved_artifact!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_alias": self.model_alias, "model_name": self.model_name,
            "model_version": self.model_version, "model_kind": self.model_kind.value,
            "series": self.series.to_dict(), "horizon_seconds": self.horizon_seconds,
            "target_quantile": self.target_quantile, "overall": self.overall.to_dict(),
            "folds": [f.to_dict() for f in self.folds],
            "monte_carlo": self.monte_carlo.to_dict() if self.monte_carlo is not None else None,
            "saved_artifact": self.saved_artifact.to_dict() if self.saved_artifact is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeriesModelResult:
        m = _validate_keys(data, allowed=_SERIES_MODEL_ALL, required=_SERIES_MODEL_REQ, context="SeriesModelResult")
        raw_folds = m.get("folds", ())
        if not isinstance(raw_folds, (list, tuple)):
            raise ValueError(f"folds must be a list or tuple, got {raw_folds!r}")
        raw_mc, raw_art = m.get("monte_carlo"), m.get("saved_artifact")
        return cls(
            model_alias=m["model_alias"], model_name=m["model_name"], model_version=m["model_version"],
            model_kind=_parse_model_kind(m["model_kind"]), series=_parse_series_ref(m["series"]),
            horizon_seconds=m["horizon_seconds"], target_quantile=m["target_quantile"],
            overall=BacktestEvaluationSummary.from_dict(m["overall"]),
            folds=tuple(FoldResult.from_dict(item) for item in raw_folds),
            monte_carlo=TrialDistributionSummary.from_dict(raw_mc) if raw_mc is not None else None,
            saved_artifact=SavedArtifactRecord.from_dict(raw_art) if raw_art is not None else None,
        )


@dataclass(frozen=True)
class BacktestRunResult:
    """Top-level immutable output produced by a completed backtesting run."""

    run_id: str
    spec: ExperimentSpec
    spec_sha256: str
    started_utc: int
    completed_utc: int
    results: tuple[SeriesModelResult, ...]
    predictions_path: str | None = None

    def __post_init__(self) -> None:
        validate_path_id(self.run_id, "run_id", max_len=128)
        if not isinstance(self.spec, ExperimentSpec):
            raise ValueError(f"spec must be ExperimentSpec, got {self.spec!r}")
        validate_sha256_hex(self.spec_sha256, "spec_sha256")
        require_non_neg_int(self.started_utc, "started_utc")
        require_non_neg_int(self.completed_utc, "completed_utc")
        if self.completed_utc < self.started_utc:
            raise ValueError(f"completed_utc ({self.completed_utc}) must be >= started_utc ({self.started_utc})")
        if not isinstance(self.results, tuple) or any(not isinstance(r, SeriesModelResult) for r in self.results):
            raise ValueError("results must be a tuple of SeriesModelResult")
        if self.predictions_path is not None:
            require_non_empty_str(self.predictions_path, "predictions_path", trimmed=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "spec": self.spec.to_dict(), "spec_sha256": self.spec_sha256,
            "started_utc": self.started_utc, "completed_utc": self.completed_utc,
            "results": [r.to_dict() for r in self.results], "predictions_path": self.predictions_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BacktestRunResult:
        m = _validate_keys(data, allowed=_RUN_RESULT_ALL, required=_RUN_RESULT_REQ, context="BacktestRunResult")
        raw_results = m["results"]
        if not isinstance(raw_results, (list, tuple)):
            raise ValueError(f"results must be a list or tuple, got {raw_results!r}")
        return cls(
            run_id=m["run_id"], spec=ExperimentSpec.from_dict(m["spec"]), spec_sha256=m["spec_sha256"],
            started_utc=m["started_utc"], completed_utc=m["completed_utc"],
            results=tuple(SeriesModelResult.from_dict(item) for item in raw_results),
            predictions_path=m.get("predictions_path"),
        )
