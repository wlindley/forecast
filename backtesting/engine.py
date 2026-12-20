from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import math
import re
import resource
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

from forecast_common.clock import Clock, SystemClock
from forecast_common.validation import (
    require_finite_float, require_non_empty_str, require_non_neg_int,
    validate_path_id, validate_sha256_hex,
)
from forecast_data import INTERVAL_SECONDS, ObjectStore, validate_5m_timestamp, validate_identifier
from forecasting import (
    ArtifactManifest, ArtifactProvenance, ContextLoader, EvaluatedSlot, Forecast,
    Forecaster, ForecasterRegistry, ForecasterStore, ForecastRequest, HistorySpec,
    InMemoryContextLoader, LocalForecasterStore, SeriesRef, default_registry, evaluate_slots,
    geometric_mean, require_aligned_span, validate_artifact_id,
)

from backtesting.metrics import (
    BacktestEvaluationSummary, ComputeCost, MetricRegistry, ScoringMetric,
    TrialDistributionSummary, aggregate_trial_summaries, default_metric_registry, summarize_backtest_slots,
)
from backtesting.monte_carlo import (
    FittedSeriesDistribution, SyntheticGeneratorRegistry, default_generator_registry,
)
from backtesting.specs import (
    PACIFIC_TZ_NAME, CalendarFilter, ExperimentSpec, HistorySubset, ModelCandidateSpec,
    ModelKind, MonteCarloSpec, WalkForwardPolicy,
)
from backtesting.splitter import BacktestFold, build_folds
from backtesting.staging import StagingConfig, compute_top_peak_days_pacific, iter_staged_chunks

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
_RUN_RESULT_ALL = _RUN_RESULT_REQ | frozenset({"predictions_path", "skipped_models"})
_SKIPPED_MODEL_KEYS = frozenset({"model_alias", "model_name", "model_kind", "horizon_seconds", "reason"})
_SERIES_REF_KEYS = frozenset({"source", "level", "key", "cohort_before_utc"})
_SERIES_REF_REQ = frozenset({"source", "level"})
_FOLD_UNIT_KEYS = frozenset({"kind", "model_version", "fold", "baseline_valid_slots", "fallback_valid_slots"})
_TRIAL_UNIT_KEYS = frozenset(
    {"kind", "trial_index", "model_version", "summary", "baseline_valid_slots", "fallback_valid_slots"}
)
_ARTIFACT_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BUILTIN_METRIC_NAMES = frozenset(default_metric_registry().names)
_PACIFIC_TZ = ZoneInfo(PACIFIC_TZ_NAME)

FoldCompleteCallback = Callable[
    ["FoldUnitRecord", tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None], None
]
TrialCompleteCallback = Callable[
    ["TrialUnitRecord", tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None], None
]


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
class SkippedModelRecord:

    model_alias: str
    model_name: str
    model_kind: ModelKind
    horizon_seconds: int
    reason: str

    def __post_init__(self) -> None:
        validate_path_id(self.model_alias, "model_alias")
        validate_identifier(self.model_name, "model_name")
        if not isinstance(self.model_kind, ModelKind):
            raise ValueError(f"model_kind must be ModelKind, got {self.model_kind!r}")
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        require_non_empty_str(self.reason, "reason", trimmed=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_alias": self.model_alias, "model_name": self.model_name,
            "model_kind": self.model_kind.value, "horizon_seconds": self.horizon_seconds,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkippedModelRecord:
        m = _validate_keys(data, allowed=_SKIPPED_MODEL_KEYS, required=_SKIPPED_MODEL_KEYS, context="SkippedModelRecord")
        return cls(
            model_alias=m["model_alias"], model_name=m["model_name"],
            model_kind=_parse_model_kind(m["model_kind"]),
            horizon_seconds=m["horizon_seconds"], reason=m["reason"],
        )


@dataclass(frozen=True)
class BacktestRunResult:

    run_id: str
    spec: ExperimentSpec
    spec_sha256: str
    started_utc: int
    completed_utc: int
    results: tuple[SeriesModelResult, ...]
    predictions_path: str | None = None
    skipped_models: tuple[SkippedModelRecord, ...] = ()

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
        if not isinstance(self.skipped_models, tuple) or any(not isinstance(s, SkippedModelRecord) for s in self.skipped_models):
            raise ValueError("skipped_models must be a tuple of SkippedModelRecord")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "spec": self.spec.to_dict(), "spec_sha256": self.spec_sha256,
            "started_utc": self.started_utc, "completed_utc": self.completed_utc,
            "results": [r.to_dict() for r in self.results], "predictions_path": self.predictions_path,
            "skipped_models": [s.to_dict() for s in self.skipped_models],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BacktestRunResult:
        m = _validate_keys(data, allowed=_RUN_RESULT_ALL, required=_RUN_RESULT_REQ, context="BacktestRunResult")
        raw_results = m["results"]
        if not isinstance(raw_results, (list, tuple)):
            raise ValueError(f"results must be a list or tuple, got {raw_results!r}")
        raw_skipped = m.get("skipped_models", ())
        if not isinstance(raw_skipped, (list, tuple)):
            raise ValueError(f"skipped_models must be a list or tuple, got {raw_skipped!r}")
        return cls(
            run_id=m["run_id"], spec=ExperimentSpec.from_dict(m["spec"]), spec_sha256=m["spec_sha256"],
            started_utc=m["started_utc"], completed_utc=m["completed_utc"],
            results=tuple(SeriesModelResult.from_dict(item) for item in raw_results),
            predictions_path=m.get("predictions_path"),
            skipped_models=tuple(SkippedModelRecord.from_dict(item) for item in raw_skipped),
        )


@dataclass(frozen=True)
class FoldUnitRecord:

    fold_result: FoldResult
    model_version: str
    baseline_valid_slots: int = 0
    fallback_valid_slots: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.fold_result, FoldResult):
            raise ValueError(f"fold_result must be FoldResult, got {self.fold_result!r}")
        require_non_empty_str(self.model_version, "model_version", trimmed=True)
        require_non_neg_int(self.baseline_valid_slots, "baseline_valid_slots")
        require_non_neg_int(self.fallback_valid_slots, "fallback_valid_slots")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "fold", "model_version": self.model_version, "fold": self.fold_result.to_dict(),
            "baseline_valid_slots": self.baseline_valid_slots, "fallback_valid_slots": self.fallback_valid_slots,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FoldUnitRecord:
        m = _validate_keys(data, allowed=_FOLD_UNIT_KEYS, required=_FOLD_UNIT_KEYS, context="FoldUnitRecord")
        if m["kind"] != "fold":
            raise ValueError(f"Expected fold unit payload, got kind={m['kind']!r}")
        return cls(
            fold_result=FoldResult.from_dict(m["fold"]), model_version=m["model_version"],
            baseline_valid_slots=m["baseline_valid_slots"], fallback_valid_slots=m["fallback_valid_slots"],
        )


@dataclass(frozen=True)
class TrialUnitRecord:

    trial_index: int
    summary: BacktestEvaluationSummary
    model_version: str
    baseline_valid_slots: int = 0
    fallback_valid_slots: int = 0

    def __post_init__(self) -> None:
        require_non_neg_int(self.trial_index, "trial_index")
        if not isinstance(self.summary, BacktestEvaluationSummary):
            raise ValueError(f"summary must be BacktestEvaluationSummary, got {self.summary!r}")
        require_non_empty_str(self.model_version, "model_version", trimmed=True)
        require_non_neg_int(self.baseline_valid_slots, "baseline_valid_slots")
        require_non_neg_int(self.fallback_valid_slots, "fallback_valid_slots")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "trial", "trial_index": self.trial_index, "model_version": self.model_version,
            "summary": self.summary.to_dict(),
            "baseline_valid_slots": self.baseline_valid_slots, "fallback_valid_slots": self.fallback_valid_slots,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialUnitRecord:
        m = _validate_keys(data, allowed=_TRIAL_UNIT_KEYS, required=_TRIAL_UNIT_KEYS, context="TrialUnitRecord")
        if m["kind"] != "trial":
            raise ValueError(f"Expected trial unit payload, got kind={m['kind']!r}")
        return cls(
            trial_index=m["trial_index"], summary=BacktestEvaluationSummary.from_dict(m["summary"]),
            model_version=m["model_version"],
            baseline_valid_slots=m["baseline_valid_slots"], fallback_valid_slots=m["fallback_valid_slots"],
        )


def _normalize_artifact_series_ids(series_ids: str | Sequence[str]) -> tuple[str, ...]:
    raw = (series_ids,) if isinstance(series_ids, str) else tuple(series_ids)
    if not raw:
        raise ValueError("series_ids must be non-empty")
    validated = tuple(require_non_empty_str(sid, "series_id", trimmed=True) for sid in raw)
    if len(set(validated)) != len(validated):
        raise ValueError(f"Duplicate series_id in series_ids: {validated!r}")
    return validated


def build_artifact_id(
    prefix: str, model_alias: str, series_ids: str | Sequence[str], horizon_seconds: int, target_quantile: float
) -> str:
    p = validate_path_id(prefix, "prefix", max_len=63)
    alias = validate_path_id(model_alias, "model_alias")
    sids = _normalize_artifact_series_ids(series_ids)
    h = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    q = _require_quantile(target_quantile)
    q_slug = f"q{q:g}".replace(".", "p")
    if len(sids) == 1:
        safe_series = _ARTIFACT_UNSAFE_RE.sub("_", sids[0]).replace("..", "_").strip("._-") or "series"
        digest_key = f"{p}|{alias}|{sids[0]}|{h}|{q:.12g}"
    else:
        sorted_ids = tuple(sorted(sids))
        safe_series = f"joint{len(sorted_ids)}"
        digest_key = f"{p}|{alias}|joint:{len(sorted_ids)}:{'|'.join(sorted_ids)}|{h}|{q:.12g}"
    digest = hashlib.sha256(digest_key.encode("utf-8")).hexdigest()[:8]
    head = f"{p}-{alias}-{safe_series}-h{h}s-{q_slug}"
    if len(head) > 119:
        head = head[:119].rstrip("._-")
    return validate_artifact_id(f"{head}-{digest}")


def _weighted_mean(values: Sequence[float | None], weights: Sequence[int]) -> float | None:
    total_w = 0
    total_vw = 0.0
    for val, w in zip(values, weights, strict=True):
        if val is not None and w > 0:
            total_w += w
            total_vw += val * w
    return None if total_w == 0 else total_vw / total_w


def _merge_custom_metrics(summaries: Sequence[BacktestEvaluationSummary]) -> tuple[tuple[str, float | None], ...]:
    names: list[str] = []
    for s in summaries:
        for name, _ in s.custom_metrics:
            if name not in names:
                names.append(name)
    weights = [s.scored_slots for s in summaries]
    return tuple((name, _weighted_mean([s.custom_metrics_dict.get(name) for s in summaries], weights)) for name in names)


def _merge_compute_cost(summaries: Sequence[BacktestEvaluationSummary]) -> ComputeCost:
    peaks = [s.compute.peak_rss_mb for s in summaries if s.compute.peak_rss_mb is not None]
    return ComputeCost(
        fit_seconds=sum(s.compute.fit_seconds for s in summaries),
        predict_seconds=sum(s.compute.predict_seconds for s in summaries),
        peak_rss_mb=max(peaks) if peaks else None,
    )


def _merged_rmse(summaries: Sequence[BacktestEvaluationSummary], total_eval: int) -> float | None:
    if total_eval == 0:
        return None
    sq_sum = sum(((s.rmse_kw or 0.0) ** 2) * s.evaluated_slots for s in summaries if s.evaluated_slots > 0)
    return math.sqrt(sq_sum / total_eval)


def merge_evaluation_summaries(
    summaries: Sequence[BacktestEvaluationSummary], *,
    baseline_counts: Sequence[int] | None = None, fallback_counts: Sequence[int] | None = None,
) -> BacktestEvaluationSummary:
    if not summaries:
        raise ValueError("summaries must be non-empty")
    q = summaries[0].target_quantile
    if any(not math.isclose(s.target_quantile, q, rel_tol=0.0, abs_tol=1e-12) for s in summaries[1:]):
        raise ValueError("All summaries must share the same target_quantile")
    eval_w, scored_w = [s.evaluated_slots for s in summaries], [s.scored_slots for s in summaries]
    base_w = list(baseline_counts) if baseline_counts is not None else scored_w
    fb_w = list(fallback_counts) if fallback_counts is not None else scored_w
    total_eval = sum(eval_w)
    max_sf = max((s.max_shortfall_kw for s in summaries if s.max_shortfall_kw is not None), default=None)
    return BacktestEvaluationSummary(
        total_slots=sum(s.total_slots for s in summaries), evaluated_slots=total_eval,
        abstained_slots=sum(s.abstained_slots for s in summaries), covered_slots=sum(s.covered_slots for s in summaries),
        missing_actual_slots=sum(s.missing_actual_slots for s in summaries), target_quantile=q,
        mean_pinball_kw=_weighted_mean([s.mean_pinball_kw for s in summaries], eval_w),
        reference_mean_actual_kw=_weighted_mean([s.reference_mean_actual_kw for s in summaries], scored_w),
        mean_excess_kw=_weighted_mean([s.mean_excess_kw for s in summaries], eval_w),
        mean_shortfall_kw=_weighted_mean([s.mean_shortfall_kw for s in summaries], eval_w),
        max_shortfall_kw=max_sf, mae_kw=_weighted_mean([s.mae_kw for s in summaries], eval_w),
        rmse_kw=_merged_rmse(summaries, total_eval), mean_bias_kw=_weighted_mean([s.mean_bias_kw for s in summaries], eval_w),
        baseline_pinball_kw=_weighted_mean([s.baseline_pinball_kw for s in summaries], base_w),
        fallback_pinball_kw=_weighted_mean([s.fallback_pinball_kw for s in summaries], fb_w),
        custom_metrics=_merge_custom_metrics(summaries), compute=_merge_compute_cost(summaries),
        reference_mean_abs_actual_kw=_weighted_mean([s.reference_mean_abs_actual_kw for s in summaries], scored_w),
    )


def _current_peak_rss_mb() -> float:
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return max(0.0, float(ru_maxrss) / divisor)


def _clamp_train_history_spec(train_history: HistorySpec, train_start_utc: int, train_as_of_utc: int) -> HistorySpec:
    max_window = train_as_of_utc - train_start_utc + INTERVAL_SECONDS
    lookback = min(train_history.lookback_seconds, max_window)
    child_lb = train_history.children_lookback_seconds
    if child_lb is not None:
        child_lb = min(child_lb, max_window)
    return HistorySpec(
        lookback_seconds=lookback, covariates=train_history.covariates,
        include_children=train_history.include_children, children_lookback_seconds=child_lb,
    )


def _extract_custom_metrics(metric_registry: MetricRegistry | None) -> tuple[ScoringMetric, ...]:
    if metric_registry is None:
        return ()
    return tuple(metric_registry.get(name) for name in metric_registry.names if name not in _BUILTIN_METRIC_NAMES)


def _count_baseline_and_fallback_slots(
    slots: Sequence[EvaluatedSlot], baseline_slots: Sequence[EvaluatedSlot] | None
) -> tuple[int, int]:
    if baseline_slots is None:
        return 0, 0
    base_by_ts = {s.target_utc: s for s in baseline_slots}
    base_valid, fb_valid = 0, 0
    for slot in slots:
        if slot.actual_kw is None:
            continue
        base = base_by_ts.get(slot.target_utc)
        if base is not None and base.actual_kw is not None and base.predicted_kw is not None:
            base_valid += 1
        eff = slot.predicted_kw if slot.predicted_kw is not None else (base.predicted_kw if base is not None else None)
        if eff is not None:
            fb_valid += 1
    return base_valid, fb_valid


def _verify_artifact_no_lookahead(manifest: ArtifactManifest, first_eval_origin_utc: int, alias: str) -> None:
    if manifest.trained_as_of_utc > first_eval_origin_utc:
        raise ValueError(
            f"Lookahead violation for ARTIFACT {alias!r} ({manifest.artifact_id!r}): "
            f"trained_as_of_utc ({manifest.trained_as_of_utc}) > first_eval_origin_utc ({first_eval_origin_utc})"
        )


def _prepare_static_candidate(
    candidate: ModelCandidateSpec, registry: ForecasterRegistry, forecaster_store: ForecasterStore | None
) -> tuple[Forecaster | None, ArtifactManifest | None, str]:
    if candidate.kind is ModelKind.DIRECT:
        fc = registry.create(candidate.name, candidate.params_dict)
        return fc, None, fc.spec.version
    if candidate.kind is ModelKind.ARTIFACT:
        if forecaster_store is None:
            raise ValueError(f"forecaster_store is required to load ARTIFACT candidate {candidate.alias!r}")
        assert candidate.artifact_id is not None
        loaded = forecaster_store.load(candidate.artifact_id)
        if loaded.manifest.model_name != candidate.name:
            raise ValueError(
                f"ARTIFACT {candidate.artifact_id!r} model_name={loaded.manifest.model_name!r} != {candidate.name!r}"
            )
        return loaded.forecaster, loaded.manifest, loaded.manifest.model_version
    return None, None, registry.get_trainable_spec(candidate.name).version


def check_candidate_horizon_compatibility(
    candidate: ModelCandidateSpec,
    horizon_seconds: int,
    *,
    forecaster_registry: ForecasterRegistry | None = None,
    forecaster_store: ForecasterStore | None = None,
    available_history_seconds: int | None = None,
) -> tuple[bool, str | None]:
    require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    if candidate.kind is ModelKind.DIRECT:
        fc = reg.create(candidate.name, candidate.params_dict)
        return fc.can_predict(horizon_seconds, available_history_seconds=available_history_seconds)
    if candidate.kind is ModelKind.TRAINABLE:
        tr = reg.create_trainable(candidate.name, candidate.params_dict)
        return tr.can_predict(horizon_seconds, available_history_seconds=available_history_seconds)
    if forecaster_store is not None and candidate.artifact_id is not None:
        loaded = forecaster_store.load(candidate.artifact_id)
        return loaded.forecaster.can_predict(horizon_seconds, available_history_seconds=available_history_seconds)
    if candidate.name in reg.names:
        fc = reg.create(candidate.name, candidate.params_dict)
        return fc.can_predict(horizon_seconds, available_history_seconds=available_history_seconds)
    return (True, None)


@dataclass(frozen=True)
class _EvalEnv:
    loader: ContextLoader
    series: SeriesRef
    horizon_seconds: int
    target_quantile: float
    registry: ForecasterRegistry
    custom_metrics: tuple[ScoringMetric, ...]
    include_baseline: bool
    staging_config: StagingConfig


def _resolve_unique_series(series: Sequence[SeriesRef], context_loader: ContextLoader) -> tuple[SeriesRef, ...]:
    if isinstance(series, (str, bytes)) or not isinstance(series, Sequence) or not series:
        raise ValueError("series must be a non-empty sequence of SeriesRef")
    resolved: list[SeriesRef] = []
    seen: set[str] = set()
    for ref in series:
        if not isinstance(ref, SeriesRef):
            raise TypeError(f"series elements must be SeriesRef, got {type(ref).__name__}")
        res = context_loader.resolve_series(ref)
        if res.canonical_id in seen:
            raise ValueError(f"Duplicate resolved series: {res.canonical_id!r}")
        seen.add(res.canonical_id)
        resolved.append(res)
    return tuple(resolved)


def _fit_trainable_for_window(
    candidate: ModelCandidateSpec, training_series: Sequence[SeriesRef], loader: ContextLoader,
    registry: ForecasterRegistry, *, horizon_seconds: int, target_quantile: float,
    train_start_utc: int, train_as_of_utc: int,
) -> tuple[Forecaster, float]:
    trainable = registry.create_trainable(candidate.name, candidate.params_dict)
    clamped = _clamp_train_history_spec(trainable.train_history, train_start_utc, train_as_of_utc)
    train_ctxs = tuple(loader.load_context(s, as_of_utc=train_as_of_utc, history_spec=clamped) for s in training_series)
    t0 = time.perf_counter()
    fitted = trainable.fit(train_ctxs, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
    return fitted, max(0.0, time.perf_counter() - t0)


def _evaluate_forecaster_on_origins(
    forecaster: Forecaster, env: _EvalEnv, origins: tuple[int, ...]
) -> tuple[tuple[EvaluatedSlot, ...], float]:
    h = forecaster.spec.history
    forecasts: dict[int, Forecast | None] = {}
    actuals: dict[int, float | None] = {}
    predict_seconds = 0.0
    for win in iter_staged_chunks(
        env.loader, env.series, eval_start_utc=origins[0], eval_end_utc=origins[-1] + INTERVAL_SECONDS,
        horizon_seconds=env.horizon_seconds, max_lookback_seconds=h.lookback_seconds, config=env.staging_config,
        covariates=h.covariates, include_children=h.include_children, children_lookback_seconds=h.children_lookback_seconds,
    ):
        lo, hi = bisect_left(origins, win.chunk_start_utc), bisect_left(origins, win.chunk_end_utc)
        for origin_utc in origins[lo:hi]:
            ctx = win.loader.load_context(env.series, as_of_utc=origin_utc, history_spec=h)
            req = ForecastRequest(origin_utc, env.horizon_seconds, env.target_quantile)
            t0 = time.perf_counter()
            forecasts[origin_utc + env.horizon_seconds] = forecaster.predict(ctx, req)
            predict_seconds += max(0.0, time.perf_counter() - t0)
            actual_pt = win.loader.load_actual(env.series, origin_utc + env.horizon_seconds)
            actuals[origin_utc + env.horizon_seconds] = None if actual_pt is None else actual_pt.load_kw
    targets = tuple(o + env.horizon_seconds for o in origins)
    slots = evaluate_slots(targets, actuals, forecasts, horizon_seconds=env.horizon_seconds, quantile=env.target_quantile)
    return slots, predict_seconds


def _resolve_peak_days(
    loader: ContextLoader, series: SeriesRef, subset: HistorySubset,
    staging_config: StagingConfig, peak_days: frozenset[date] | None,
) -> frozenset[date] | None:
    if subset.calendar_filter is None or subset.calendar_filter.top_peak_days is None or peak_days is not None:
        return peak_days
    return compute_top_peak_days_pacific(
        loader, series, start_utc=subset.start_utc, end_utc=subset.end_utc,
        top_k=subset.calendar_filter.top_peak_days, config=staging_config,
    )


def _evaluate_fold_baseline(
    fold: BacktestFold, env: _EvalEnv, baseline_cache: dict[int, tuple[EvaluatedSlot, ...]] | None
) -> tuple[EvaluatedSlot, ...]:
    if baseline_cache is not None and fold.fold_index in baseline_cache:
        return baseline_cache[fold.fold_index]
    slots, _ = _evaluate_forecaster_on_origins(env.registry.create("persistence"), env, fold.origin_timestamps_utc)
    if baseline_cache is not None:
        baseline_cache[fold.fold_index] = slots
    return slots


def _evaluate_fold_with_forecaster(
    fold: BacktestFold, forecaster: Forecaster, fit_s: float, env: _EvalEnv,
    baseline_cache: dict[int, tuple[EvaluatedSlot, ...]] | None,
) -> tuple[FoldUnitRecord, tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None]:
    slots, pred_s = _evaluate_forecaster_on_origins(forecaster, env, fold.origin_timestamps_utc)
    base_slots = _evaluate_fold_baseline(fold, env, baseline_cache) if env.include_baseline else None
    cost = ComputeCost(fit_seconds=fit_s, predict_seconds=pred_s, peak_rss_mb=_current_peak_rss_mb())
    summary = summarize_backtest_slots(
        slots, target_quantile=env.target_quantile, baseline_slots=base_slots,
        custom_metrics=env.custom_metrics, compute=cost,
    )
    base_n, fb_n = _count_baseline_and_fallback_slots(slots, base_slots)
    fold_res = FoldResult(fold.fold_index, fold.train_start_utc, fold.train_as_of_utc, fold.eval_start_utc, fold.eval_end_utc, summary)
    return FoldUnitRecord(fold_res, forecaster.spec.version, base_n, fb_n), slots, base_slots


def _fit_single_series_window(
    candidate: ModelCandidateSpec, env: _EvalEnv, train_start_utc: int, train_as_of_utc: int
) -> tuple[Forecaster, float]:
    return _fit_trainable_for_window(
        candidate, (env.series,), env.loader, env.registry, horizon_seconds=env.horizon_seconds,
        target_quantile=env.target_quantile, train_start_utc=train_start_utc, train_as_of_utc=train_as_of_utc,
    )


def _execute_single_fold(
    fold: BacktestFold, candidate: ModelCandidateSpec, static_fc: Forecaster | None,
    env: _EvalEnv, baseline_cache: dict[int, tuple[EvaluatedSlot, ...]] | None,
) -> tuple[FoldUnitRecord, tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None]:
    forecaster, fit_s = (
        _fit_single_series_window(candidate, env, fold.train_start_utc, fold.train_as_of_utc)
        if static_fc is None else (static_fc, 0.0)
    )
    return _evaluate_fold_with_forecaster(fold, forecaster, fit_s, env, baseline_cache)


def _assemble_series_result(
    candidate: ModelCandidateSpec, model_version: str, resolved: SeriesRef,
    horizon_seconds: int, target_quantile: float, recs: Sequence[FoldUnitRecord],
) -> SeriesModelResult:
    overall = merge_evaluation_summaries(
        [r.fold_result.summary for r in recs],
        baseline_counts=[r.baseline_valid_slots for r in recs], fallback_counts=[r.fallback_valid_slots for r in recs],
    )
    return SeriesModelResult(
        candidate.alias, candidate.name, recs[-1].model_version if recs else model_version, candidate.kind,
        resolved, horizon_seconds, target_quantile, overall, folds=tuple(r.fold_result for r in recs),
    )


def _run_folds(
    folds: tuple[BacktestFold, ...], candidate: ModelCandidateSpec, static_fc: Forecaster | None,
    manifest: ArtifactManifest | None, env: _EvalEnv, cached_folds: Mapping[int, FoldUnitRecord] | None,
    on_fold_complete: FoldCompleteCallback | None, baseline_cache: dict[int, tuple[EvaluatedSlot, ...]] | None,
) -> list[FoldUnitRecord]:
    if manifest is not None:
        for fold in folds:
            _verify_artifact_no_lookahead(manifest, fold.first_eval_origin_utc, candidate.alias)
    records: list[FoldUnitRecord] = []
    for fold in folds:
        if cached_folds is not None and fold.fold_index in cached_folds:
            records.append(cached_folds[fold.fold_index])
            continue
        rec, slots, base_slots = _execute_single_fold(fold, candidate, static_fc, env, baseline_cache)
        if on_fold_complete is not None:
            on_fold_complete(rec, slots, base_slots)
        records.append(rec)
    return records


def run_walk_forward_candidate(
    candidate: ModelCandidateSpec, series: SeriesRef, subset: HistorySubset, policy: WalkForwardPolicy,
    context_loader: ContextLoader, *, horizon_seconds: int, target_quantile: float,
    forecaster_registry: ForecasterRegistry | None = None, forecaster_store: ForecasterStore | None = None,
    metric_registry: MetricRegistry | None = None, include_persistence_baseline: bool = True,
    staging_config: StagingConfig = StagingConfig(), peak_day_dates_pacific: frozenset[date] | None = None,
    cached_folds: Mapping[int, FoldUnitRecord] | None = None, on_fold_complete: FoldCompleteCallback | None = None,
    baseline_cache: dict[int, tuple[EvaluatedSlot, ...]] | None = None,
) -> SeriesModelResult:
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    resolved = context_loader.resolve_series(series)
    peak_days = _resolve_peak_days(context_loader, resolved, subset, staging_config, peak_day_dates_pacific)
    folds = build_folds(subset, policy, horizon_seconds=horizon_seconds, peak_day_dates_pacific=peak_days)
    static_fc, manifest, model_version = _prepare_static_candidate(candidate, reg, forecaster_store)
    env = _EvalEnv(
        context_loader, resolved, horizon_seconds, target_quantile, reg,
        _extract_custom_metrics(metric_registry), include_persistence_baseline, staging_config,
    )
    recs = _run_folds(folds, candidate, static_fc, manifest, env, cached_folds, on_fold_complete, baseline_cache)
    return _assemble_series_result(candidate, model_version, resolved, horizon_seconds, target_quantile, recs)


def _group_folds_by_train_window(
    folds_by_series: Mapping[SeriesRef, tuple[BacktestFold, ...]], resolved_series: tuple[SeriesRef, ...]
) -> list[tuple[tuple[int, int], list[tuple[SeriesRef, BacktestFold]]]]:
    by_window: dict[tuple[int, int], list[tuple[SeriesRef, BacktestFold]]] = {}
    for ref in resolved_series:
        for fold in folds_by_series[ref]:
            by_window.setdefault((fold.train_start_utc, fold.train_as_of_utc), []).append((ref, fold))
    return [(win, by_window[win]) for win in sorted(by_window, key=lambda w: (w[1], w[0]))]


def _run_joint_window(
    window: tuple[int, int], tasks: Sequence[tuple[SeriesRef, BacktestFold]], candidate: ModelCandidateSpec,
    resolved_series: tuple[SeriesRef, ...], loader: ContextLoader, registry: ForecasterRegistry,
    envs: Mapping[SeriesRef, _EvalEnv], records: dict[SeriesRef, dict[int, FoldUnitRecord]], *,
    horizon_seconds: int, target_quantile: float,
    on_fold_complete_by_series: Mapping[SeriesRef, FoldCompleteCallback] | None,
    baseline_caches: Mapping[SeriesRef, dict[int, tuple[EvaluatedSlot, ...]]] | None,
) -> None:
    pending = [(ref, fold) for ref, fold in tasks if fold.fold_index not in records[ref]]
    if not pending:
        return
    forecaster, fit_s = _fit_trainable_for_window(
        candidate, resolved_series, loader, registry, horizon_seconds=horizon_seconds,
        target_quantile=target_quantile, train_start_utc=window[0], train_as_of_utc=window[1],
    )
    for ref, fold in pending:
        bcache = baseline_caches.get(ref) if baseline_caches is not None else None
        rec, slots, base_slots = _evaluate_fold_with_forecaster(fold, forecaster, fit_s, envs[ref], bcache)
        records[ref][fold.fold_index] = rec
        cb = on_fold_complete_by_series.get(ref) if on_fold_complete_by_series is not None else None
        if cb is not None:
            cb(rec, slots, base_slots)


def _prepare_joint_series_state(
    resolved: tuple[SeriesRef, ...], subset: HistorySubset, policy: WalkForwardPolicy,
    context_loader: ContextLoader, reg: ForecasterRegistry, custom: tuple[ScoringMetric, ...], *,
    horizon_seconds: int, target_quantile: float, include_persistence_baseline: bool,
    staging_config: StagingConfig, peak_days_by_series: Mapping[SeriesRef, frozenset[date] | None] | None,
    cached_folds_by_series: Mapping[SeriesRef, Mapping[int, FoldUnitRecord]] | None,
) -> tuple[dict[SeriesRef, tuple[BacktestFold, ...]], dict[SeriesRef, _EvalEnv], dict[SeriesRef, dict[int, FoldUnitRecord]]]:
    folds_by_series: dict[SeriesRef, tuple[BacktestFold, ...]] = {}
    envs: dict[SeriesRef, _EvalEnv] = {}
    records: dict[SeriesRef, dict[int, FoldUnitRecord]] = {}
    for ref in resolved:
        pk = peak_days_by_series.get(ref) if peak_days_by_series is not None else None
        peak_days = _resolve_peak_days(context_loader, ref, subset, staging_config, pk)
        folds_by_series[ref] = build_folds(subset, policy, horizon_seconds=horizon_seconds, peak_day_dates_pacific=peak_days)
        envs[ref] = _EvalEnv(context_loader, ref, horizon_seconds, target_quantile, reg, custom, include_persistence_baseline, staging_config)
        records[ref] = dict(cached_folds_by_series.get(ref, {})) if cached_folds_by_series is not None else {}
    return folds_by_series, envs, records


def run_walk_forward_joint_trainable(
    candidate: ModelCandidateSpec, series_list: Sequence[SeriesRef], subset: HistorySubset, policy: WalkForwardPolicy,
    context_loader: ContextLoader, *, horizon_seconds: int, target_quantile: float,
    forecaster_registry: ForecasterRegistry | None = None, metric_registry: MetricRegistry | None = None,
    include_persistence_baseline: bool = True, staging_config: StagingConfig = StagingConfig(),
    peak_days_by_series: Mapping[SeriesRef, frozenset[date] | None] | None = None,
    cached_folds_by_series: Mapping[SeriesRef, Mapping[int, FoldUnitRecord]] | None = None,
    on_fold_complete_by_series: Mapping[SeriesRef, FoldCompleteCallback] | None = None,
    baseline_caches: Mapping[SeriesRef, dict[int, tuple[EvaluatedSlot, ...]]] | None = None,
) -> tuple[SeriesModelResult, ...]:
    if candidate.kind is not ModelKind.TRAINABLE:
        raise ValueError(f"run_walk_forward_joint_trainable requires TRAINABLE candidate, got {candidate.kind.value!r}")
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    resolved = _resolve_unique_series(series_list, context_loader)
    model_version = reg.get_trainable_spec(candidate.name).version
    folds_by_series, envs, records = _prepare_joint_series_state(
        resolved, subset, policy, context_loader, reg, _extract_custom_metrics(metric_registry),
        horizon_seconds=horizon_seconds, target_quantile=target_quantile, include_persistence_baseline=include_persistence_baseline,
        staging_config=staging_config, peak_days_by_series=peak_days_by_series, cached_folds_by_series=cached_folds_by_series,
    )
    for window, tasks in _group_folds_by_train_window(folds_by_series, resolved):
        _run_joint_window(
            window, tasks, candidate, resolved, context_loader, reg, envs, records, horizon_seconds=horizon_seconds,
            target_quantile=target_quantile, on_fold_complete_by_series=on_fold_complete_by_series, baseline_caches=baseline_caches,
        )
    return tuple(_assemble_series_result(candidate, model_version, ref, horizon_seconds, target_quantile, [records[ref][f.fold_index] for f in folds_by_series[ref]]) for ref in resolved)


def _sync_artifact_to_gcs(
    forecaster_store: ForecasterStore, artifact_id: str,
    object_store: ObjectStore | None, artifact_bucket_uri: str | None,
) -> str | None:
    if object_store is None and artifact_bucket_uri is None:
        return None
    if object_store is None or artifact_bucket_uri is None:
        raise ValueError("object_store and artifact_bucket_uri must both be set or both be None")
    if not isinstance(forecaster_store, LocalForecasterStore):
        raise TypeError(f"GCS artifact sync requires LocalForecasterStore, got {type(forecaster_store).__name__}")
    gcs_uri = f"{_validate_gcs_uri(artifact_bucket_uri, 'artifact_bucket_uri').rstrip('/')}/{artifact_id}"
    object_store.rsync(forecaster_store.artifact_dir(artifact_id), gcs_uri)
    return gcs_uri


def _build_provenance_tags(
    run_id: str, model_alias: str, summaries: Sequence[BacktestEvaluationSummary], subset: HistorySubset
) -> tuple[tuple[str, str], ...]:
    merged = summaries[0] if len(summaries) == 1 else merge_evaluation_summaries(summaries)
    norm_vals = [s.normalized_pinball_pct for s in summaries if s.normalized_pinball_pct is not None]
    mean_norm = geometric_mean(norm_vals) if len(norm_vals) == len(summaries) and norm_vals else None
    return (
        ("run_id", run_id), ("model_alias", model_alias), ("series_count", str(len(summaries))),
        ("mean_pinball_kw", "" if merged.mean_pinball_kw is None else f"{merged.mean_pinball_kw:.6f}"),
        ("mean_normalized_pinball_pct", "" if mean_norm is None else f"{mean_norm:.6f}"),
        ("coverage_pct", "" if merged.coverage_pct is None else f"{merged.coverage_pct:.4f}"),
        ("subset_start_utc", str(subset.start_utc)), ("subset_end_utc", str(subset.end_utc)),
    )


def fit_and_save_final_model(
    candidate: ModelCandidateSpec, series: Sequence[SeriesRef], subset: HistorySubset,
    context_loader: ContextLoader, forecaster_store: ForecasterStore, *,
    run_id: str, horizon_seconds: int, target_quantile: float, overall_summaries: Sequence[BacktestEvaluationSummary],
    forecaster_registry: ForecasterRegistry | None = None, save_artifact_prefix: str | None = None,
    object_store: ObjectStore | None = None, artifact_bucket_uri: str | None = None, clock: Clock | None = None,
) -> SavedArtifactRecord:
    if candidate.kind is not ModelKind.TRAINABLE:
        raise ValueError(f"fit_and_save_final_model requires TRAINABLE candidate, got {candidate.kind.value!r}")
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    resolved = _resolve_unique_series(series, context_loader)
    if len(overall_summaries) != len(resolved):
        raise ValueError(f"overall_summaries length ({len(overall_summaries)}) must match series length ({len(resolved)})")
    final_as_of = subset.end_utc - INTERVAL_SECONDS
    fitted, _ = _fit_trainable_for_window(
        candidate, resolved, context_loader, reg, horizon_seconds=horizon_seconds,
        target_quantile=target_quantile, train_start_utc=subset.start_utc, train_as_of_utc=final_as_of,
    )
    sids = tuple(s.canonical_id for s in resolved)
    art_id = build_artifact_id(save_artifact_prefix or run_id, candidate.alias, sids, horizon_seconds, target_quantile)
    created_utc = int((clock or SystemClock()).now_utc().timestamp())
    prov = ArtifactProvenance(
        art_id, resolved, final_as_of, horizon_seconds, target_quantile, created_utc,
        tags=_build_provenance_tags(run_id, candidate.alias, overall_summaries, subset),
    )
    manifest = forecaster_store.save(fitted, prov, overwrite=True)
    gcs_uri = _sync_artifact_to_gcs(forecaster_store, manifest.artifact_id, object_store, artifact_bucket_uri)
    return SavedArtifactRecord(candidate.alias, ",".join(sids), horizon_seconds, target_quantile, manifest.artifact_id, final_as_of, gcs_uri=gcs_uri)


def fit_calibration_distribution(
    context_loader: ContextLoader, series: SeriesRef, mc: MonteCarloSpec,
    generator_registry: SyntheticGeneratorRegistry | None = None,
) -> FittedSeriesDistribution:
    gen_reg = generator_registry if generator_registry is not None else default_generator_registry()
    resolved = context_loader.resolve_series(series)
    cal_as_of = mc.calibration_end_utc - INTERVAL_SECONDS
    cal_ctx = context_loader.load_context(
        resolved, as_of_utc=cal_as_of, history_spec=HistorySpec(mc.calibration_duration_seconds)
    )
    return gen_reg.get(mc.generator).fit(cal_ctx.target, cal_ctx.timezone)


def _matches_calendar(
    ts: int, months: frozenset[int], weekdays: frozenset[int], hours: frozenset[int], peak_days: frozenset[date] | None
) -> bool:
    local = datetime.fromtimestamp(ts, tz=_PACIFIC_TZ)
    return (
        (not months or local.month in months)
        and (not weekdays or local.weekday() in weekdays)
        and (not hours or local.hour in hours)
        and (peak_days is None or local.date() in peak_days)
    )


def _select_synthetic_eval_origins(
    synth_loader: ContextLoader, resolved: SeriesRef, synth_start: int, synth_end: int, *,
    horizon_seconds: int, stride_seconds: int, calendar_filter: CalendarFilter | None,
    staging_config: StagingConfig,
) -> tuple[int, ...]:
    eval_end = synth_end - horizon_seconds
    if synth_start >= eval_end:
        raise ValueError(
            f"Monte Carlo duration_seconds ({synth_end - synth_start}) must exceed horizon_seconds ({horizon_seconds})"
        )
    candidates = range(synth_start, eval_end, stride_seconds)
    if calendar_filter is None or calendar_filter.is_empty:
        return tuple(candidates)
    peak_days = (
        compute_top_peak_days_pacific(
            synth_loader, resolved, start_utc=synth_start, end_utc=synth_end,
            top_k=calendar_filter.top_peak_days, config=staging_config,
        )
        if calendar_filter.top_peak_days is not None else None
    )
    months, weekdays, hours = frozenset(calendar_filter.months), frozenset(calendar_filter.weekdays), frozenset(calendar_filter.pacific_hours)
    matched = tuple(ts for ts in candidates if _matches_calendar(ts, months, weekdays, hours, peak_days))
    if not matched:
        raise ValueError("No synthetic evaluation origins matched the calendar filter")
    return matched


def _run_mc_trial_on_path(
    trial_index: int, candidate: ModelCandidateSpec, forecaster: Forecaster, manifest: ArtifactManifest | None,
    synth_env: _EvalEnv, synth_start: int, synth_end: int, *, policy: WalkForwardPolicy,
    calendar_filter: CalendarFilter | None, fit_seconds: float,
) -> tuple[TrialUnitRecord, tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None]:
    origins = _select_synthetic_eval_origins(
        synth_env.loader, synth_env.series, synth_start, synth_end,
        horizon_seconds=synth_env.horizon_seconds, stride_seconds=policy.origin_stride_seconds,
        calendar_filter=calendar_filter, staging_config=synth_env.staging_config,
    )
    if manifest is not None:
        _verify_artifact_no_lookahead(manifest, origins[0], candidate.alias)
    slots, pred_s = _evaluate_forecaster_on_origins(forecaster, synth_env, origins)
    base_slots = (
        _evaluate_forecaster_on_origins(synth_env.registry.create("persistence"), synth_env, origins)[0]
        if synth_env.include_baseline else None
    )
    cost = ComputeCost(fit_seconds=fit_seconds, predict_seconds=pred_s, peak_rss_mb=_current_peak_rss_mb())
    summary = summarize_backtest_slots(
        slots, target_quantile=synth_env.target_quantile, baseline_slots=base_slots,
        custom_metrics=synth_env.custom_metrics, compute=cost,
    )
    base_n, fb_n = _count_baseline_and_fallback_slots(slots, base_slots)
    return TrialUnitRecord(trial_index, summary, forecaster.spec.version, base_n, fb_n), slots, base_slots


def _run_mc_trial_train_on_synthetic(
    trial_index: int, candidate: ModelCandidateSpec, static_fc: Forecaster | None, manifest: ArtifactManifest | None,
    synth_env: _EvalEnv, synth_start: int, synth_end: int, *, subset: HistorySubset, policy: WalkForwardPolicy,
) -> tuple[TrialUnitRecord, tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None]:
    synth_subset = HistorySubset(synth_start, synth_end, calendar_filter=subset.calendar_filter, reconciled_only=subset.reconciled_only)
    peak_days = _resolve_peak_days(synth_env.loader, synth_env.series, synth_subset, synth_env.staging_config, None)
    folds = build_folds(synth_subset, policy, horizon_seconds=synth_env.horizon_seconds, peak_day_dates_pacific=peak_days)
    if manifest is not None:
        for fold in folds:
            _verify_artifact_no_lookahead(manifest, fold.first_eval_origin_utc, candidate.alias)
    fold_recs: list[FoldUnitRecord] = []
    all_slots: list[EvaluatedSlot] = []
    all_base: list[EvaluatedSlot] = []
    for fold in folds:
        rec, slots, base_slots = _execute_single_fold(fold, candidate, static_fc, synth_env, None)
        fold_recs.append(rec)
        all_slots.extend(slots)
        if base_slots is not None:
            all_base.extend(base_slots)
    summary = merge_evaluation_summaries(
        [r.fold_result.summary for r in fold_recs],
        baseline_counts=[r.baseline_valid_slots for r in fold_recs], fallback_counts=[r.fallback_valid_slots for r in fold_recs],
    )
    base_n, fb_n = sum(r.baseline_valid_slots for r in fold_recs), sum(r.fallback_valid_slots for r in fold_recs)
    return TrialUnitRecord(trial_index, summary, fold_recs[-1].model_version, base_n, fb_n), tuple(all_slots), (
        tuple(all_base) if synth_env.include_baseline else None
    )


def _run_one_mc_trial(
    idx: int, candidate: ModelCandidateSpec, mc: MonteCarloSpec, subset: HistorySubset, policy: WalkForwardPolicy,
    real_env: _EvalEnv, synth_loader: ContextLoader, static_fc: Forecaster | None,
    manifest: ArtifactManifest | None, fit_seconds: float,
) -> tuple[TrialUnitRecord, tuple[EvaluatedSlot, ...], tuple[EvaluatedSlot, ...] | None]:
    synth_start, synth_end = mc.calibration_end_utc, mc.calibration_end_utc + mc.duration_seconds
    synth_env = _EvalEnv(
        synth_loader, real_env.series, real_env.horizon_seconds, real_env.target_quantile,
        real_env.registry, real_env.custom_metrics, real_env.include_baseline, real_env.staging_config,
    )
    if mc.train_on_synthetic:
        return _run_mc_trial_train_on_synthetic(
            idx, candidate, static_fc, manifest, synth_env, synth_start, synth_end, subset=subset, policy=policy,
        )
    assert static_fc is not None
    return _run_mc_trial_on_path(
        idx, candidate, static_fc, manifest, synth_env, synth_start, synth_end,
        policy=policy, calendar_filter=subset.calendar_filter, fit_seconds=fit_seconds,
    )


def _execute_mc_trials(
    candidate: ModelCandidateSpec, series: SeriesRef, mc: MonteCarloSpec, subset: HistorySubset,
    policy: WalkForwardPolicy, real_env: _EvalEnv, dist: FittedSeriesDistribution,
    gen_reg: SyntheticGeneratorRegistry, static_fc: Forecaster | None, manifest: ArtifactManifest | None,
    cached_trials: Mapping[int, TrialUnitRecord] | None, on_trial_complete: TrialCompleteCallback | None,
) -> list[TrialUnitRecord]:
    generator = gen_reg.get(mc.generator)
    resolved = real_env.series
    default_keys = {(series.source, series.level): resolved.key} if (series.key is None and resolved.key is not None) else None
    has_uncached = any(cached_trials is None or i not in cached_trials for i in range(mc.trials))
    cal_fit_s = 0.0
    if not mc.train_on_synthetic and static_fc is None and has_uncached:
        static_fc, cal_fit_s = _fit_single_series_window(candidate, real_env, mc.calibration_start_utc, mc.calibration_end_utc - INTERVAL_SECONDS)
    records: list[TrialUnitRecord] = []
    fit_attributed = False
    for idx in range(mc.trials):
        if cached_trials is not None and idx in cached_trials:
            records.append(cached_trials[idx])
            continue
        synth_data = generator.sample(dist, start_utc=mc.calibration_end_utc, duration_seconds=mc.duration_seconds, seed=mc.seed_base + idx, stress=mc.stress)
        rec, slots, base_slots = _run_one_mc_trial(
            idx, candidate, mc, subset, policy, real_env, InMemoryContextLoader((synth_data,), default_keys=default_keys),
            static_fc, manifest, 0.0 if fit_attributed else cal_fit_s,
        )
        fit_attributed = True
        if on_trial_complete is not None:
            on_trial_complete(rec, slots, base_slots)
        records.append(rec)
    return records


def run_monte_carlo_candidate(
    candidate: ModelCandidateSpec, series: SeriesRef, mc: MonteCarloSpec, subset: HistorySubset,
    policy: WalkForwardPolicy, context_loader: ContextLoader, *, horizon_seconds: int, target_quantile: float,
    forecaster_registry: ForecasterRegistry | None = None, generator_registry: SyntheticGeneratorRegistry | None = None,
    forecaster_store: ForecasterStore | None = None, metric_registry: MetricRegistry | None = None,
    include_persistence_baseline: bool = True, staging_config: StagingConfig = StagingConfig(),
    fitted_distribution: FittedSeriesDistribution | None = None,
    cached_trials: Mapping[int, TrialUnitRecord] | None = None, on_trial_complete: TrialCompleteCallback | None = None,
) -> SeriesModelResult:
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    gen_reg = generator_registry if generator_registry is not None else default_generator_registry()
    resolved = context_loader.resolve_series(series)
    dist = fitted_distribution or fit_calibration_distribution(context_loader, resolved, mc, gen_reg)
    static_fc, manifest, model_version = _prepare_static_candidate(candidate, reg, forecaster_store)
    real_env = _EvalEnv(
        context_loader, resolved, horizon_seconds, target_quantile, reg,
        _extract_custom_metrics(metric_registry), include_persistence_baseline, staging_config,
    )
    recs = _execute_mc_trials(candidate, series, mc, subset, policy, real_env, dist, gen_reg, static_fc, manifest, cached_trials, on_trial_complete)
    summaries = [r.summary for r in recs]
    overall = merge_evaluation_summaries(summaries, baseline_counts=[r.baseline_valid_slots for r in recs], fallback_counts=[r.fallback_valid_slots for r in recs])
    return SeriesModelResult(
        candidate.alias, candidate.name, recs[-1].model_version if recs else model_version, candidate.kind,
        resolved, horizon_seconds, target_quantile, overall, folds=(), monte_carlo=aggregate_trial_summaries(summaries),
    )
