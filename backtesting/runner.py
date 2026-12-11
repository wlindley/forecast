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
import csv
import hashlib
import json
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from forecast_common.clock import Clock
from forecasting import EvaluatedSlot

from backtesting.checkpoint import CheckpointStore, CompletedWorkUnit, WorkUnitKey
from backtesting.engine import FoldUnitRecord, TrialUnitRecord
from backtesting.specs import ExperimentSpec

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
