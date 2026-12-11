"""Status-page `models` (`Model Performance`) SectionSnapshot JSON builder.

User docs:
    Call `build_models_snapshot(run_result, clock, predictions_csv_path=...,
    previous_snapshot=...)` to emit a compact, schema-v1 `SectionSnapshot`-
    compatible JSON dict for the `"models"` section, containing the sorted
    leaderboard, optional streaming forecast-vs-actual traces (`detailTail`,
    `hourly`, bounded `exceedances`), Monte Carlo trial distributions, bounded
    `recentRuns` history, and a single `HistoryPoint`. Persist atomically via
    `write_models_snapshot(snapshot, path)`.

Maintainer docs:
    Depends strictly on stdlib, `forecast_common`, `forecast_data`, public
    `forecasting`, and lower `backtesting` modules (`engine`, `metrics`,
    `runner`)—never imports `status_page` (preserving `quality/contract/layers.json`).
    All JSON numbers are validated finite (`allow_nan=False`) and `predictions.csv`
    is streamed in bounded memory per trace key.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
from datetime import datetime
import heapq
import json
import math
from pathlib import Path
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.files import atomic_write_text
from forecast_data import INTERVAL_SECONDS
from forecasting import CANONICAL_TIMEZONE, format_pacific_iso

from backtesting.engine import BacktestRunResult, SavedArtifactRecord, SeriesModelResult
from backtesting.metrics import MetricQuantiles, TrialDistributionSummary
from backtesting.runner import PREDICTION_CSV_COLUMNS

MODELS_SCHEMA_VERSION: Final[int] = 1
MODELS_SECTION_ID: Final[str] = "models"
MODELS_CATEGORY: Final[str] = "forecasting"
MODELS_TITLE: Final[str] = "Model Performance"
MODELS_FRESHNESS_SECONDS: Final[int] = 7 * 86400
MAX_EXCEEDANCE_MARKERS: Final[int] = 250
MAX_RECENT_RUNS: Final[int] = 20
MAX_DETAIL_POINTS: Final[int] = 288

__all__ = [
    "MAX_DETAIL_POINTS",
    "MAX_EXCEEDANCE_MARKERS",
    "MAX_RECENT_RUNS",
    "MODELS_CATEGORY",
    "MODELS_FRESHNESS_SECONDS",
    "MODELS_SCHEMA_VERSION",
    "MODELS_SECTION_ID",
    "MODELS_TITLE",
    "build_models_snapshot",
    "write_models_snapshot",
]


def _coerce_finite_json(value: Any) -> tuple[bool, Any]:
    if value is None or isinstance(value, (bool, int, str)):
        return True, value
    if isinstance(value, float):
        return (math.isfinite(value), value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                return False, None
            ok, coerced = _coerce_finite_json(v)
            if not ok:
                return False, None
            out[k] = coerced
        return True, out
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            ok, coerced = _coerce_finite_json(item)
            if not ok:
                return False, None
            items.append(coerced)
        return True, items
    return False, None


def _leaderboard_sort_key(res: SeriesModelResult) -> tuple[str, int, float, bool, float, str]:
    pb = res.overall.mean_pinball_kw
    return (
        res.series.canonical_id, res.horizon_seconds, res.target_quantile,
        pb is None, 0.0 if pb is None else pb, res.model_alias,
    )


def _best_result(sorted_results: Sequence[SeriesModelResult]) -> SeriesModelResult | None:
    if not sorted_results:
        return None
    return min(
        sorted_results,
        key=lambda r: (
            r.overall.mean_pinball_kw is None,
            0.0 if r.overall.mean_pinball_kw is None else r.overall.mean_pinball_kw,
            r.series.canonical_id, r.horizon_seconds, r.target_quantile, r.model_alias,
        ),
    )


def _serialize_saved_artifact(art: SavedArtifactRecord) -> dict[str, Any]:
    return {
        "modelAlias": art.model_alias, "seriesId": art.series_id,
        "horizonSeconds": art.horizon_seconds, "targetQuantile": art.target_quantile,
        "artifactId": art.artifact_id, "trainedAsOfUtc": art.trained_as_of_utc,
        "trainedAsOfPacific": format_pacific_iso(art.trained_as_of_utc), "gcsUri": art.gcs_uri,
    }


def _serialize_metric_quantiles(q: MetricQuantiles) -> dict[str, Any]:
    return {
        "nValid": q.n_valid, "mean": q.mean, "std": q.std, "min": q.min,
        "p05": q.p05, "p50": q.p50, "p95": q.p95, "max": q.max,
    }


def _serialize_mc_summary(mc: TrialDistributionSummary) -> dict[str, Any]:
    return {
        "trialCount": mc.trial_count, "slaTargetCoveragePct": mc.sla_target_coverage_pct,
        "slaPassCount": mc.sla_pass_count, "slaPassRatePct": mc.sla_pass_rate_pct,
        "pinballP50Kw": mc.mean_pinball_kw.p50, "pinballP95Kw": mc.mean_pinball_kw.p95,
        "coverageP05Pct": mc.coverage_pct.p05, "coverageP50Pct": mc.coverage_pct.p50,
    }


def _serialize_mc_distribution(res: SeriesModelResult) -> dict[str, Any]:
    assert res.monte_carlo is not None
    mc = res.monte_carlo
    return {
        "modelAlias": res.model_alias, "seriesId": res.series.canonical_id,
        "horizonSeconds": res.horizon_seconds, "targetQuantile": res.target_quantile,
        "trialCount": mc.trial_count, "slaTargetCoveragePct": mc.sla_target_coverage_pct,
        "slaPassCount": mc.sla_pass_count, "slaPassRatePct": mc.sla_pass_rate_pct,
        "pinballKw": _serialize_metric_quantiles(mc.mean_pinball_kw),
        "normalizedPinballPct": _serialize_metric_quantiles(mc.normalized_pinball_pct),
        "pinballSkillScore": _serialize_metric_quantiles(mc.pinball_skill_score),
        "coveragePct": _serialize_metric_quantiles(mc.coverage_pct),
        "meanExcessKw": _serialize_metric_quantiles(mc.mean_excess_kw),
        "maxShortfallKw": _serialize_metric_quantiles(mc.max_shortfall_kw),
        "abstentionRatePct": _serialize_metric_quantiles(mc.abstention_rate_pct),
        "maeKw": _serialize_metric_quantiles(mc.mae_kw),
        "rmseKw": _serialize_metric_quantiles(mc.rmse_kw),
    }


def _serialize_leaderboard_entry(res: SeriesModelResult) -> dict[str, Any]:
    s = res.overall
    return {
        "modelAlias": res.model_alias, "modelName": res.model_name,
        "modelVersion": res.model_version, "modelKind": res.model_kind.value,
        "seriesId": res.series.canonical_id, "horizonSeconds": res.horizon_seconds,
        "targetQuantile": res.target_quantile, "meanPinballKw": s.mean_pinball_kw,
        "normalizedPinballPct": s.normalized_pinball_pct, "pinballSkillScore": s.pinball_skill_score,
        "fallbackPinballKw": s.fallback_pinball_kw, "coveragePct": s.coverage_pct,
        "exceedanceCount": s.exceedance_count, "exceedanceRatePct": s.exceedance_rate_pct,
        "meanExcessKw": s.mean_excess_kw, "meanShortfallKw": s.mean_shortfall_kw,
        "maxShortfallKw": s.max_shortfall_kw, "abstentionRatePct": s.abstention_rate_pct,
        "maeKw": s.mae_kw, "rmseKw": s.rmse_kw, "meanBiasKw": s.mean_bias_kw,
        "evaluatedSlots": s.evaluated_slots, "abstainedSlots": s.abstained_slots,
        "totalSlots": s.total_slots, "fitSeconds": s.compute.fit_seconds,
        "predictSeconds": s.compute.predict_seconds, "peakRssMb": s.compute.peak_rss_mb,
        "foldCount": len(res.folds),
        "savedArtifact": None if res.saved_artifact is None else _serialize_saved_artifact(res.saved_artifact),
        "monteCarlo": None if res.monte_carlo is None else _serialize_mc_summary(res.monte_carlo),
    }


def _series_ids_for_run(run_result: BacktestRunResult) -> list[str]:
    if run_result.results:
        return list(dict.fromkeys(r.series.canonical_id for r in run_result.results))
    return [s.canonical_id for s in run_result.spec.series]


def _serialize_latest_run(run_result: BacktestRunResult, series_ids: Sequence[str]) -> dict[str, Any]:
    spec = run_result.spec
    return {
        "runId": run_result.run_id, "specName": spec.name, "specSha256": run_result.spec_sha256,
        "mode": spec.mode.value, "startedUtc": run_result.started_utc, "completedUtc": run_result.completed_utc,
        "startedPacific": format_pacific_iso(run_result.started_utc),
        "completedPacific": format_pacific_iso(run_result.completed_utc),
        "seriesIds": list(series_ids), "horizonsSeconds": list(spec.horizons_seconds),
        "targetQuantiles": list(spec.target_quantiles),
        "includePersistenceBaseline": spec.include_persistence_baseline,
    }


def _serialize_recent_run_entry(
    run_result: BacktestRunResult,
    series_ids: Sequence[str],
    sorted_results: Sequence[SeriesModelResult],
    best: SeriesModelResult | None,
) -> dict[str, Any]:
    return {
        "runId": run_result.run_id, "specName": run_result.spec.name, "mode": run_result.spec.mode.value,
        "startedUtc": run_result.started_utc, "completedUtc": run_result.completed_utc,
        "completedPacific": format_pacific_iso(run_result.completed_utc),
        "seriesCount": len(series_ids), "modelCount": len({r.model_alias for r in sorted_results}),
        "resultCount": len(sorted_results), "bestModelAlias": None if best is None else best.model_alias,
        "bestSeriesId": None if best is None else best.series.canonical_id,
        "bestMeanPinballKw": None if best is None else best.overall.mean_pinball_kw,
        "bestCoveragePct": None if best is None else best.overall.coverage_pct,
    }


def _merge_recent_runs(
    current: dict[str, Any], previous_snapshot: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = [current]
    seen: set[str] = {str(current["runId"])}
    prev_payload = previous_snapshot.get("payload") if isinstance(previous_snapshot, Mapping) else None
    raw_prev = prev_payload.get("recentRuns") if isinstance(prev_payload, Mapping) else None
    if not isinstance(raw_prev, (list, tuple)):
        return merged
    for item in raw_prev:
        if len(merged) >= MAX_RECENT_RUNS or not isinstance(item, Mapping):
            continue
        rid = item.get("runId")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            continue
        ok, coerced = _coerce_finite_json(item)
        if ok and isinstance(coerced, dict):
            seen.add(rid)
            merged.append(coerced)
    return merged


def _best_pinball_by_series(sorted_results: Sequence[SeriesModelResult]) -> dict[str, float | None]:
    best: dict[str, float | None] = {}
    for res in sorted_results:
        sid = res.series.canonical_id
        pb = res.overall.mean_pinball_kw
        if sid not in best:
            best[sid] = pb
        else:
            cur = best[sid]
            if pb is not None and (cur is None or pb < cur):
                best[sid] = pb
    return best


def _build_history_point(
    run_result: BacktestRunResult, now_dt: datetime, sorted_results: Sequence[SeriesModelResult],
) -> dict[str, Any]:
    return {
        "pointId": f"{run_result.run_id}-{MODELS_SECTION_ID}",
        "timestamp": format_iso_utc(now_dt),
        "metrics": {
            "runId": run_result.run_id, "mode": run_result.spec.mode.value,
            "specName": run_result.spec.name, "modelCount": len({r.model_alias for r in sorted_results}),
            "bestPinballBySeries": _best_pinball_by_series(sorted_results),
        },
    }


def _build_summary_text(
    run_result: BacktestRunResult, sorted_results: Sequence[SeriesModelResult], best: SeriesModelResult | None,
) -> str:
    if best is None:
        return f"Run {run_result.run_id} ({run_result.spec.mode.value}): no evaluated results."
    model_count = len({r.model_alias for r in sorted_results})
    pb = best.overall.mean_pinball_kw
    cov = best.overall.coverage_pct
    pb_str = "n/a" if pb is None else f"{pb:.3f} kW"
    cov_str = "n/a" if cov is None else f"{cov:.1f}%"
    return (
        f"Run {run_result.run_id} ({run_result.spec.mode.value}) · "
        f"{model_count} models · best: {best.model_alias} (pinball {pb_str}, cov {cov_str})"
    )


_TraceKey = tuple[str, str, int, float]


@dataclass
class _HourlyBucketAcc:
    """Streaming O(1)-memory accumulator for one hourly envelope bucket."""

    actual_min: float | None = None
    actual_max: float | None = None
    actual_sum: float = 0.0
    actual_count: int = 0
    peak_key: tuple[float, float] | None = None
    forecast_at_max_actual: float | None = None
    pred_sum: float = 0.0
    pred_count: int = 0
    exceedance_count: int = 0
    abstained_count: int = 0
    slot_count: int = 0

    def add(self, actual_kw: float | None, pred_kw: float | None, *, is_exc: bool, abstained: bool) -> None:
        self.slot_count += 1
        if actual_kw is not None:
            self.actual_min = actual_kw if self.actual_min is None else min(self.actual_min, actual_kw)
            self.actual_max = actual_kw if self.actual_max is None else max(self.actual_max, actual_kw)
            self.actual_sum += actual_kw
            self.actual_count += 1
            sf = max(0.0, actual_kw - pred_kw) if pred_kw is not None else 0.0
            key = (actual_kw, sf)
            if self.peak_key is None or key > self.peak_key:
                self.peak_key = key
                self.forecast_at_max_actual = pred_kw
        if pred_kw is not None:
            self.pred_sum += pred_kw
            self.pred_count += 1
        if is_exc:
            self.exceedance_count += 1
        if abstained:
            self.abstained_count += 1

    def to_dict(self, bucket_start: int) -> dict[str, Any]:
        return {
            "bucketStartUtc": bucket_start, "actualMinKw": self.actual_min,
            "actualMeanKw": (self.actual_sum / self.actual_count) if self.actual_count else None,
            "actualMaxKw": self.actual_max, "forecastAtMaxActualKw": self.forecast_at_max_actual,
            "forecastMeanKw": (self.pred_sum / self.pred_count) if self.pred_count else None,
            "exceedanceCount": self.exceedance_count, "abstainedCount": self.abstained_count,
            "slotCount": self.slot_count,
        }


@dataclass
class _TraceAcc:
    """Bounded streaming trace accumulator (detail tail, hourly buckets, worst exceedances)."""

    detail_heap: list[tuple[int, int, dict[str, Any]]] = field(default_factory=list)
    exc_heap: list[tuple[float, int, int, dict[str, Any]]] = field(default_factory=list)
    buckets: dict[int, _HourlyBucketAcc] = field(default_factory=dict)
    total_exceedances: int = 0
    selected_trial: int | None = None
    seq: int = 0

    def add_row(
        self, unit_type: str, unit_index: int, target_utc: int,
        actual_kw: float | None, pred_kw: float | None, base_kw: float | None,
    ) -> None:
        # Monte Carlo trials share identical timestamps; keep the first representative trial for trace plotting.
        if unit_type == "trial":
            if self.selected_trial is None:
                self.selected_trial = unit_index
            elif unit_index != self.selected_trial:
                return
        if actual_kw is None and pred_kw is None:
            return
        self.seq += 1
        is_exc = actual_kw is not None and pred_kw is not None and pred_kw < actual_kw
        abstained = actual_kw is not None and pred_kw is None
        self._record_detail(target_utc, actual_kw, pred_kw, base_kw, is_exc)
        # Half-open (bucket_start, bucket_start + 3600] matches `forecasting.snapshot` 12-slot hourly envelopes.
        bucket_start = ((target_utc - INTERVAL_SECONDS) // 3600) * 3600
        self.buckets.setdefault(bucket_start, _HourlyBucketAcc()).add(
            actual_kw, pred_kw, is_exc=is_exc, abstained=abstained,
        )
        if is_exc and actual_kw is not None and pred_kw is not None:
            self._record_exceedance(target_utc, actual_kw, pred_kw)

    def _record_detail(
        self, target_utc: int, actual_kw: float | None, pred_kw: float | None,
        base_kw: float | None, is_exc: bool,
    ) -> None:
        pt = {
            "tsUtc": target_utc, "actualKw": actual_kw, "forecastKw": pred_kw,
            "baselineKw": base_kw, "isExceedance": is_exc,
        }
        entry = (target_utc, self.seq, pt)
        if len(self.detail_heap) < MAX_DETAIL_POINTS:
            heapq.heappush(self.detail_heap, entry)
        elif (target_utc, self.seq) > (self.detail_heap[0][0], self.detail_heap[0][1]):
            heapq.heapreplace(self.detail_heap, entry)

    def _record_exceedance(self, target_utc: int, actual_kw: float, pred_kw: float) -> None:
        self.total_exceedances += 1
        shortfall = actual_kw - pred_kw
        marker = {"tsUtc": target_utc, "actualKw": actual_kw, "forecastKw": pred_kw, "shortfallKw": shortfall}
        # Min-heap on (shortfall, -target_utc) evicts smallest shortfall (and later timestamps on ties).
        entry = (shortfall, -target_utc, self.seq, marker)
        if len(self.exc_heap) < MAX_EXCEEDANCE_MARKERS:
            heapq.heappush(self.exc_heap, entry)
        elif (shortfall, -target_utc) > (self.exc_heap[0][0], self.exc_heap[0][1]):
            heapq.heapreplace(self.exc_heap, entry)

    def to_dict(self, key: _TraceKey) -> dict[str, Any]:
        series_id, model_alias, horizon_s, quantile = key
        detail = [item[2] for item in sorted(self.detail_heap, key=lambda x: (x[0], x[1]))]
        hourly = [self.buckets[b].to_dict(b) for b in sorted(self.buckets)]
        exceedances = [item[3] for item in sorted(self.exc_heap, key=lambda x: (x[3]["tsUtc"], x[2]))]
        return {
            "seriesId": series_id, "modelAlias": model_alias,
            "horizonSeconds": horizon_s, "targetQuantile": quantile,
            "detailTail": detail, "hourly": hourly, "exceedances": exceedances,
            "totalExceedances": self.total_exceedances,
            "exceedancesTruncated": self.total_exceedances > MAX_EXCEEDANCE_MARKERS,
        }


def _parse_opt_float(raw: str, field_name: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float in predictions CSV column {field_name!r}: {raw!r}")
    return val


def _consume_csv_row(row: Mapping[str, str], accumulators: dict[_TraceKey, _TraceAcc]) -> None:
    quantile = float(row["target_quantile"])
    if not math.isfinite(quantile):
        raise ValueError(f"Non-finite target_quantile in predictions CSV: {row['target_quantile']!r}")
    key: _TraceKey = (row["series_id"], row["model_alias"], int(row["horizon_seconds"]), quantile)
    acc = accumulators.setdefault(key, _TraceAcc())
    acc.add_row(
        row["unit_type"], int(row["unit_index"]), int(row["target_utc"]),
        _parse_opt_float(row["actual_kw"], "actual_kw"),
        _parse_opt_float(row["predicted_kw"], "predicted_kw"),
        _parse_opt_float(row["baseline_predicted_kw"], "baseline_predicted_kw"),
    )


def _resolve_predictions_path(
    predictions_csv_path: Path | str | None, run_result: BacktestRunResult,
) -> Path | None:
    if predictions_csv_path is not None:
        if not isinstance(predictions_csv_path, (Path, str)):
            raise TypeError(
                f"predictions_csv_path must be Path, str, or None, got {type(predictions_csv_path).__name__}"
            )
        return Path(predictions_csv_path)
    return Path(run_result.predictions_path) if run_result.predictions_path is not None else None


def _extract_traces_from_csv(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except OSError:
        return []
    accumulators: dict[_TraceKey, _TraceAcc] = {}
    with handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return []
        missing = sorted(set(PREDICTION_CSV_COLUMNS) - set(reader.fieldnames))
        if missing:
            raise ValueError(f"predictions CSV missing required columns: {missing}")
        for row in reader:
            _consume_csv_row(row, accumulators)
    return [accumulators[k].to_dict(k) for k in sorted(accumulators)]


def _validate_snapshot_inputs(
    run_result: object, clock: object, previous_snapshot: object,
) -> datetime:
    if not isinstance(run_result, BacktestRunResult):
        raise TypeError(f"run_result must be BacktestRunResult, got {type(run_result).__name__}")
    if not isinstance(clock, Clock):
        raise TypeError(f"clock must be Clock, got {type(clock).__name__}")
    if previous_snapshot is not None and not isinstance(previous_snapshot, Mapping):
        raise TypeError(f"previous_snapshot must be Mapping or None, got {type(previous_snapshot).__name__}")
    return require_utc(clock.now_utc(), "clock.now_utc()")


def build_models_snapshot(
    run_result: BacktestRunResult,
    clock: Clock,
    *,
    predictions_csv_path: Path | str | None = None,
    previous_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-v1 `SectionSnapshot`-compatible dict for `"models"`."""
    now_dt = _validate_snapshot_inputs(run_result, clock, previous_snapshot)
    csv_path = _resolve_predictions_path(predictions_csv_path, run_result)
    sorted_results = sorted(run_result.results, key=_leaderboard_sort_key)
    series_ids = _series_ids_for_run(run_result)
    best = _best_result(sorted_results)
    recent_entry = _serialize_recent_run_entry(run_result, series_ids, sorted_results, best)
    payload: dict[str, Any] = {
        "schemaVersion": MODELS_SCHEMA_VERSION, "timezone": CANONICAL_TIMEZONE,
        "latestRun": _serialize_latest_run(run_result, series_ids),
        "leaderboard": [_serialize_leaderboard_entry(r) for r in sorted_results],
        "traces": _extract_traces_from_csv(csv_path),
        "monteCarloDistributions": [_serialize_mc_distribution(r) for r in sorted_results if r.monte_carlo is not None],
        "recentRuns": _merge_recent_runs(recent_entry, previous_snapshot),
    }
    return {
        "schemaVersion": MODELS_SCHEMA_VERSION, "sectionId": MODELS_SECTION_ID,
        "category": MODELS_CATEGORY, "title": MODELS_TITLE,
        "generatedAt": format_iso_utc(now_dt), "status": "ok" if sorted_results else "pending",
        "freshnessMaxAgeSeconds": MODELS_FRESHNESS_SECONDS,
        "summary": _build_summary_text(run_result, sorted_results, best),
        "payload": payload, "history": [_build_history_point(run_result, now_dt, sorted_results)],
    }


def write_models_snapshot(snapshot: Mapping[str, Any], path: Path | str) -> Path:
    """Validate finite JSON (`allow_nan=False`) and write a models snapshot atomically."""
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"snapshot must be a Mapping, got {type(snapshot).__name__}")
    ok, normalized = _coerce_finite_json(snapshot)
    if not ok:
        raise ValueError("snapshot must contain only finite JSON-serializable values")
    rendered = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return atomic_write_text(path, rendered)
