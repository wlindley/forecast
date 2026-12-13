"""Checkpointed, single-flight backtest orchestrator and streaming prediction exporter.

User docs:
    Construct `BacktestRunner(context_loader, ...)` with optional
    `ForecasterStore`, `CheckpointStore`, and `ObjectStore` +
    `artifact_bucket_uri`, then call `runner.run(spec, run_id=..., out_dir=...,
    lock_path=..., resume=...)` to execute walk-forward verification,
    train-and-verify with artifact persistence/GCS sync, or Monte Carlo trials.
    Use `compute_spec_sha256(spec)` to compute the canonical SHA-256 digest of
    an `ExperimentSpec`.

Maintainer docs:
    Top-level orchestrator module in `backtesting` depending on `specs`,
    `staging`, `checkpoint`, `metrics`, `monte_carlo`, `engine`,
    `forecast_common`, `forecast_data`, and `forecasting` (strict one-way DAG).
    Acquires `RunLock` before validating checkpoints, validates checkpoints
    before opening `predictions.csv`, records every completed fold/trial
    immediately, and writes `run_result.json` atomically via
    `forecast_common.files.atomic_write_text`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import csv
from dataclasses import dataclass, field, replace
from datetime import date
import hashlib
import json
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from forecast_common.clock import Clock, SystemClock
from forecast_common.files import atomic_write_text
from forecast_common.validation import require_non_empty_str, validate_path_id
from forecast_data import ObjectStore
from forecasting import (
    ContextLoader, EvaluatedSlot, ForecasterRegistry, ForecasterStore,
    LocalForecasterStore, SeriesRef, default_registry,
)

from backtesting.checkpoint import CheckpointStore, CompletedWorkUnit, RunLock, WorkUnitKey
from backtesting.engine import (
    BacktestRunResult, FoldUnitRecord, SeriesModelResult, TrialUnitRecord,
    fit_and_save_final_model, fit_calibration_distribution,
    run_monte_carlo_candidate, run_walk_forward_candidate, run_walk_forward_joint_trainable,
)
from backtesting.metrics import MetricRegistry, default_metric_registry
from backtesting.monte_carlo import (
    FittedSeriesDistribution, SyntheticGeneratorRegistry, default_generator_registry,
)
from backtesting.specs import ExperimentSpec, ModelCandidateSpec, ModelKind, RunMode
from backtesting.staging import StagingConfig, compute_top_peak_days_pacific

PREDICTION_CSV_COLUMNS: tuple[str, ...] = (
    "model_alias", "series_id", "horizon_seconds", "target_quantile",
    "unit_type", "unit_index", "origin_utc", "target_utc",
    "actual_kw", "predicted_kw", "baseline_predicted_kw", "covered", "pinball_kw",
)


def compute_spec_sha256(spec: ExperimentSpec) -> str:
    """Compute the deterministic lowercase SHA-256 hex digest of an `ExperimentSpec`."""
    if not isinstance(spec, ExperimentSpec):
        raise TypeError(f"spec must be ExperimentSpec, got {type(spec).__name__}")
    canonical = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fmt_opt_float(val: float | None) -> str:
    return "" if val is None else f"{val:.6f}"


def _fmt_opt_bool(val: bool | None) -> str:
    return "" if val is None else ("true" if val else "false")


class _PredictionCsvStream:
    """Streaming CSV writer appending per-slot predictions without buffering in RAM."""

    def __init__(self, path: Path, *, resume: bool) -> None:
        self._path = path
        self._resume = resume
        self._handle: TextIO | None = None
        self._writer: Any = None

    def __enter__(self) -> _PredictionCsvStream:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        appending = self._resume and self._path.is_file() and self._path.stat().st_size > 0
        self._handle = self._path.open("a" if appending else "w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._handle)
        if not appending:
            self._writer.writerow(PREDICTION_CSV_COLUMNS)
            self._handle.flush()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None

    def write_slots(
        self, model_alias: str, series_id: str, horizon_seconds: int, target_quantile: float,
        unit_type: str, unit_index: int, slots: Sequence[EvaluatedSlot],
        baseline_slots: Sequence[EvaluatedSlot] | None,
    ) -> None:
        if self._writer is None or self._handle is None:
            return
        base_by_ts = {s.target_utc: s.predicted_kw for s in baseline_slots} if baseline_slots is not None else {}
        for slot in slots:
            self._writer.writerow((
                model_alias, series_id, horizon_seconds, target_quantile, unit_type, unit_index,
                slot.origin_utc, slot.target_utc, _fmt_opt_float(slot.actual_kw),
                _fmt_opt_float(slot.predicted_kw), _fmt_opt_float(base_by_ts.get(slot.target_utc)),
                _fmt_opt_bool(slot.covered), _fmt_opt_float(slot.pinball_kw),
            ))
        self._handle.flush()


class _UnitRecorder:
    """Per-slice callback recording completed fold/trial units to checkpoint and CSV."""

    def __init__(
        self, run_id: str, model_alias: str, series_id: str, horizon_seconds: int, target_quantile: float,
        checkpoint_store: CheckpointStore | None, csv_stream: _PredictionCsvStream | None, clock: Clock,
    ) -> None:
        self._run_id = run_id
        self._model_alias = model_alias
        self._series_id = series_id
        self._horizon = horizon_seconds
        self._quantile = target_quantile
        self._checkpoint = checkpoint_store
        self._csv = csv_stream
        self._clock = clock

    def _record_checkpoint(self, unit_index: int, payload: Mapping[str, object]) -> None:
        if self._checkpoint is None:
            return
        key = WorkUnitKey(self._model_alias, self._series_id, self._horizon, self._quantile, unit_index)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        now_utc = int(self._clock.now_utc().timestamp())
        self._checkpoint.record_completed(self._run_id, CompletedWorkUnit(key, payload_json, now_utc))

    def on_fold(
        self, rec: FoldUnitRecord, slots: tuple[EvaluatedSlot, ...], base_slots: tuple[EvaluatedSlot, ...] | None
    ) -> None:
        idx = rec.fold_result.fold_index
        self._record_checkpoint(idx, rec.to_dict())
        if self._csv is not None:
            self._csv.write_slots(self._model_alias, self._series_id, self._horizon, self._quantile, "fold", idx, slots, base_slots)

    def on_trial(
        self, rec: TrialUnitRecord, slots: tuple[EvaluatedSlot, ...], base_slots: tuple[EvaluatedSlot, ...] | None
    ) -> None:
        idx = rec.trial_index
        self._record_checkpoint(idx, rec.to_dict())
        if self._csv is not None:
            self._csv.write_slots(self._model_alias, self._series_id, self._horizon, self._quantile, "trial", idx, slots, base_slots)


def _extract_cached_folds(
    completed: Mapping[WorkUnitKey, CompletedWorkUnit],
    model_alias: str, series_id: str, horizon_seconds: int, target_quantile: float,
) -> dict[int, FoldUnitRecord]:
    out: dict[int, FoldUnitRecord] = {}
    for key, unit in completed.items():
        if (key.model_alias, key.series_id, key.horizon_seconds, key.target_quantile) == (
            model_alias, series_id, horizon_seconds, target_quantile
        ):
            out[key.unit_index] = FoldUnitRecord.from_dict(unit.payload)
    return out


def _extract_cached_trials(
    completed: Mapping[WorkUnitKey, CompletedWorkUnit],
    model_alias: str, series_id: str, horizon_seconds: int, target_quantile: float,
) -> dict[int, TrialUnitRecord]:
    out: dict[int, TrialUnitRecord] = {}
    for key, unit in completed.items():
        if (key.model_alias, key.series_id, key.horizon_seconds, key.target_quantile) == (
            model_alias, series_id, horizon_seconds, target_quantile
        ):
            out[key.unit_index] = TrialUnitRecord.from_dict(unit.payload)
    return out


def _validate_gcs_config(
    object_store: ObjectStore | None, artifact_bucket_uri: str | None, forecaster_store: ForecasterStore | None
) -> str | None:
    if object_store is None and artifact_bucket_uri is None:
        return None
    if object_store is None or artifact_bucket_uri is None:
        raise ValueError("object_store and artifact_bucket_uri must both be set or both be None")
    if not isinstance(object_store, ObjectStore):
        raise TypeError(f"object_store must implement ObjectStore, got {type(object_store).__name__}")
    uri = require_non_empty_str(artifact_bucket_uri, "artifact_bucket_uri", trimmed=True)
    if not uri.startswith("gs://") or not uri[5:].strip("/"):
        raise ValueError(f"artifact_bucket_uri must be a valid gs://<bucket>/... URI, got {uri!r}")
    if not isinstance(forecaster_store, LocalForecasterStore):
        raise TypeError("GCS artifact sync requires forecaster_store to be a LocalForecasterStore")
    return uri.rstrip("/")


@dataclass
class _RunSession:
    completed: dict[WorkUnitKey, CompletedWorkUnit]
    csv_stream: _PredictionCsvStream | None
    resolved_series: dict[SeriesRef, SeriesRef] = field(default_factory=dict)
    peak_days: dict[SeriesRef, frozenset[date] | None] = field(default_factory=dict)
    baseline_caches: dict[tuple[SeriesRef, int, float], dict[int, tuple[EvaluatedSlot, ...]]] = field(default_factory=dict)
    mc_dists: dict[SeriesRef, FittedSeriesDistribution] = field(default_factory=dict)


class BacktestRunner:
    """Checkpointed, single-flight orchestrator for walk-forward, training, and Monte Carlo runs."""

    def __init__(
        self, context_loader: ContextLoader, *,
        forecaster_registry: ForecasterRegistry | None = None, generator_registry: SyntheticGeneratorRegistry | None = None,
        metric_registry: MetricRegistry | None = None, forecaster_store: ForecasterStore | None = None,
        checkpoint_store: CheckpointStore | None = None, object_store: ObjectStore | None = None,
        artifact_bucket_uri: str | None = None, staging_config: StagingConfig = StagingConfig(),
        clock: Clock | None = None,
    ) -> None:
        if not isinstance(context_loader, ContextLoader):
            raise TypeError(f"context_loader must implement ContextLoader, got {type(context_loader).__name__}")
        if not isinstance(staging_config, StagingConfig):
            raise TypeError(f"staging_config must be StagingConfig, got {type(staging_config).__name__}")
        self._loader = context_loader
        self._forecaster_registry = forecaster_registry if forecaster_registry is not None else default_registry()
        self._generator_registry = generator_registry if generator_registry is not None else default_generator_registry()
        self._metric_registry = metric_registry if metric_registry is not None else default_metric_registry()
        self._forecaster_store, self._checkpoint_store, self._object_store = forecaster_store, checkpoint_store, object_store
        self._artifact_bucket_uri = _validate_gcs_config(object_store, artifact_bucket_uri, forecaster_store)
        self._staging_config = staging_config
        self._clock = clock if clock is not None else SystemClock()

    def _prepare_checkpoints(
        self, run_id: str, spec_sha256: str, started_utc: int, *, resume: bool
    ) -> dict[WorkUnitKey, CompletedWorkUnit]:
        if self._checkpoint_store is None:
            if resume:
                raise ValueError("resume=True requires a checkpoint_store")
            return {}
        if resume:
            self._checkpoint_store.verify_resume(run_id, spec_sha256)
            return self._checkpoint_store.list_completed(run_id)
        self._checkpoint_store.init_run(run_id, spec_sha256, started_utc)
        return {}

    def _resolve_series(self, session: _RunSession, series: SeriesRef) -> SeriesRef:
        if series not in session.resolved_series:
            session.resolved_series[series] = self._loader.resolve_series(series)
        return session.resolved_series[series]

    def _get_peak_days(self, session: _RunSession, spec: ExperimentSpec, resolved: SeriesRef) -> frozenset[date] | None:
        if resolved not in session.peak_days:
            cf = spec.subset.calendar_filter
            session.peak_days[resolved] = (
                compute_top_peak_days_pacific(
                    self._loader, resolved, start_utc=spec.subset.start_utc, end_utc=spec.subset.end_utc,
                    top_k=cf.top_peak_days, config=self._staging_config,
                )
                if (cf is not None and cf.top_peak_days is not None) else None
            )
        return session.peak_days[resolved]

    def _get_mc_dist(self, session: _RunSession, spec: ExperimentSpec, resolved: SeriesRef) -> FittedSeriesDistribution:
        assert spec.monte_carlo is not None
        if resolved not in session.mc_dists:
            session.mc_dists[resolved] = fit_calibration_distribution(self._loader, resolved, spec.monte_carlo, self._generator_registry)
        return session.mc_dists[resolved]

    def _run_walk_forward_slice(
        self, session: _RunSession, spec: ExperimentSpec, run_id: str,
        cand: ModelCandidateSpec, resolved: SeriesRef, horizon: int, quantile: float,
    ) -> SeriesModelResult:
        recorder = _UnitRecorder(
            run_id, cand.alias, resolved.canonical_id, horizon, quantile,
            self._checkpoint_store, session.csv_stream, self._clock,
        )
        cached = _extract_cached_folds(session.completed, cand.alias, resolved.canonical_id, horizon, quantile)
        base_cache = session.baseline_caches.setdefault((resolved, horizon, quantile), {})
        return run_walk_forward_candidate(
            cand, resolved, spec.subset, spec.walk_forward, self._loader,
            horizon_seconds=horizon, target_quantile=quantile, forecaster_registry=self._forecaster_registry,
            forecaster_store=self._forecaster_store, metric_registry=self._metric_registry,
            include_persistence_baseline=spec.include_persistence_baseline, staging_config=self._staging_config,
            peak_day_dates_pacific=self._get_peak_days(session, spec, resolved),
            cached_folds=cached, on_fold_complete=recorder.on_fold, baseline_cache=base_cache,
        )

    def _run_joint_trainable_group(
        self, session: _RunSession, spec: ExperimentSpec, run_id: str,
        cand: ModelCandidateSpec, resolved_series: tuple[SeriesRef, ...], horizon: int, quantile: float,
    ) -> tuple[SeriesModelResult, ...]:
        peak_days = {ref: self._get_peak_days(session, spec, ref) for ref in resolved_series}
        cached = {ref: _extract_cached_folds(session.completed, cand.alias, ref.canonical_id, horizon, quantile) for ref in resolved_series}
        callbacks = {
            ref: _UnitRecorder(run_id, cand.alias, ref.canonical_id, horizon, quantile, self._checkpoint_store, session.csv_stream, self._clock).on_fold
            for ref in resolved_series
        }
        base_caches = {ref: session.baseline_caches.setdefault((ref, horizon, quantile), {}) for ref in resolved_series}
        results = run_walk_forward_joint_trainable(
            cand, resolved_series, spec.subset, spec.walk_forward, self._loader,
            horizon_seconds=horizon, target_quantile=quantile, forecaster_registry=self._forecaster_registry,
            metric_registry=self._metric_registry, include_persistence_baseline=spec.include_persistence_baseline,
            staging_config=self._staging_config, peak_days_by_series=peak_days,
            cached_folds_by_series=cached, on_fold_complete_by_series=callbacks, baseline_caches=base_caches,
        )
        if spec.mode is RunMode.TRAIN_AND_VERIFY and self._forecaster_store is not None:
            saved = fit_and_save_final_model(
                cand, resolved_series, spec.subset, self._loader, self._forecaster_store, run_id=run_id,
                horizon_seconds=horizon, target_quantile=quantile, overall_summaries=[r.overall for r in results],
                forecaster_registry=self._forecaster_registry, save_artifact_prefix=spec.save_artifact_prefix,
                object_store=self._object_store, artifact_bucket_uri=self._artifact_bucket_uri, clock=self._clock,
            )
            return tuple(replace(r, saved_artifact=saved) for r in results)
        return results

    def _run_monte_carlo_slice(
        self, session: _RunSession, spec: ExperimentSpec, run_id: str,
        cand: ModelCandidateSpec, resolved: SeriesRef, horizon: int, quantile: float,
    ) -> SeriesModelResult:
        assert spec.monte_carlo is not None
        recorder = _UnitRecorder(
            run_id, cand.alias, resolved.canonical_id, horizon, quantile,
            self._checkpoint_store, session.csv_stream, self._clock,
        )
        cached = _extract_cached_trials(session.completed, cand.alias, resolved.canonical_id, horizon, quantile)
        return run_monte_carlo_candidate(
            cand, resolved, spec.monte_carlo, spec.subset, spec.walk_forward, self._loader,
            horizon_seconds=horizon, target_quantile=quantile, forecaster_registry=self._forecaster_registry,
            generator_registry=self._generator_registry, forecaster_store=self._forecaster_store,
            metric_registry=self._metric_registry, include_persistence_baseline=spec.include_persistence_baseline,
            staging_config=self._staging_config, fitted_distribution=self._get_mc_dist(session, spec, resolved),
            cached_trials=cached, on_trial_complete=recorder.on_trial,
        )

    def _run_candidate_slices(
        self, session: _RunSession, spec: ExperimentSpec, run_id: str,
        cand: ModelCandidateSpec, resolved_series: tuple[SeriesRef, ...],
    ) -> list[SeriesModelResult]:
        if spec.mode is RunMode.TRAIN_AND_VERIFY and cand.kind is ModelKind.TRAINABLE:
            by_key: dict[tuple[SeriesRef, int, float], SeriesModelResult] = {}
            for horizon in spec.horizons_seconds:
                for quantile in spec.target_quantiles:
                    for res in self._run_joint_trainable_group(session, spec, run_id, cand, resolved_series, horizon, quantile):
                        by_key[(res.series, horizon, quantile)] = res
            return [by_key[(ref, h, q)] for ref in resolved_series for h in spec.horizons_seconds for q in spec.target_quantiles]
        out: list[SeriesModelResult] = []
        for resolved in resolved_series:
            for horizon in spec.horizons_seconds:
                for quantile in spec.target_quantiles:
                    if spec.mode is RunMode.MONTE_CARLO:
                        out.append(self._run_monte_carlo_slice(session, spec, run_id, cand, resolved, horizon, quantile))
                    else:
                        out.append(self._run_walk_forward_slice(session, spec, run_id, cand, resolved, horizon, quantile))
        return out

    def _execute_spec(self, session: _RunSession, spec: ExperimentSpec, run_id: str) -> tuple[SeriesModelResult, ...]:
        resolved_series = tuple(self._resolve_series(session, ref) for ref in spec.series)
        results: list[SeriesModelResult] = []
        for cand in spec.models:
            results.extend(self._run_candidate_slices(session, spec, run_id, cand, resolved_series))
        return tuple(results)

    def run(
        self, spec: ExperimentSpec, *, run_id: str, out_dir: Path | str | None = None,
        lock_path: Path | str | None = None, resume: bool = False,
    ) -> BacktestRunResult:
        """Execute `spec` with optional locking, checkpoint resume, and atomic artifact export."""
        rid = validate_path_id(run_id, "run_id", max_len=128)
        if not isinstance(resume, bool):
            raise ValueError(f"resume must be bool, got {resume!r}")
        spec_sha256 = compute_spec_sha256(spec)
        out_path = Path(out_dir) if out_dir is not None else None
        predictions_path = str(out_path / "predictions.csv") if out_path is not None else None
        with ExitStack() as stack:
            if lock_path is not None:
                stack.enter_context(RunLock(lock_path))
            started_utc = int(self._clock.now_utc().timestamp())
            completed = self._prepare_checkpoints(rid, spec_sha256, started_utc, resume=resume)
            csv_stream = (
                stack.enter_context(_PredictionCsvStream(out_path / "predictions.csv", resume=resume))
                if out_path is not None else None
            )
            results = self._execute_spec(_RunSession(completed, csv_stream), spec, rid)
            completed_utc = max(started_utc, int(self._clock.now_utc().timestamp()))
            run_result = BacktestRunResult(rid, spec, spec_sha256, started_utc, completed_utc, results, predictions_path)
            if out_path is not None:
                atomic_write_text(
                    out_path / "run_result.json",
                    json.dumps(run_result.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
                )
        return run_result
