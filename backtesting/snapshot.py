from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import heapq
import json
import math
from pathlib import Path
from typing import Any, Final

from forecast_common import (
    TRACE_DATA_DIR,
    build_trace_filename,
    include_detail_tail,
    round_kw,
    trace_bucket_seconds,
)
from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.files import atomic_write_text
from forecast_data import INTERVAL_SECONDS
from forecasting import CANONICAL_TIMEZONE, format_horizon_slug, format_pacific_iso

from backtesting.engine import BacktestRunResult, SavedArtifactRecord, SeriesModelResult, SkippedModelRecord
from backtesting.metrics import MetricQuantiles, TrialDistributionSummary
from backtesting.runner import PREDICTION_CSV_COLUMNS
from backtesting.specs import RunMode

MODELS_SCHEMA_VERSION: Final[int] = 1
MODELS_SECTION_ID: Final[str] = "models"
MODELS_CATEGORY: Final[str] = "forecasting"
MODELS_TITLE: Final[str] = "Model Performance"
MODELS_FRESHNESS_SECONDS: Final[int] = 7 * 86400
MAX_EXCEEDANCE_MARKERS: Final[int] = 250
MAX_RECENT_RUNS: Final[int] = 20
MAX_DETAIL_POINTS: Final[int] = 288
TRACES_FILENAME: Final[str] = "traces.json"

__all__ = [
    "MAX_DETAIL_POINTS", "MAX_EXCEEDANCE_MARKERS", "MAX_RECENT_RUNS", "MODELS_CATEGORY",
    "MODELS_FRESHNESS_SECONDS", "MODELS_SCHEMA_VERSION", "MODELS_SECTION_ID", "MODELS_TITLE",
    "TRACES_FILENAME", "build_models_snapshot", "extract_traces_from_csv", "format_run_markdown",
    "load_traces_file", "models_section_id", "split_models_traces", "write_models_snapshot",
    "write_trace_shards", "write_traces_file",
]


def models_section_id(horizon_seconds: int) -> str:
    return f"{MODELS_SECTION_ID}_{format_horizon_slug(horizon_seconds)}"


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


def _geomean_wql(values: Sequence[float]) -> float:
    if any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _best_result(sorted_results: Sequence[SeriesModelResult]) -> SeriesModelResult | None:
    if not sorted_results:
        return None
    by_alias: dict[str, dict[str, list[float]]] = {}
    for res in sorted_results:
        wql = res.overall.normalized_pinball_pct
        if wql is not None and math.isfinite(wql) and wql >= 0.0:
            by_alias.setdefault(res.model_alias, {}).setdefault(res.series.canonical_id, []).append(wql)
    if by_alias:
        max_s = max(len(m) for m in by_alias.values())
        winner_alias = min(
            (a for a, m in by_alias.items() if len(m) == max_s),
            key=lambda a: (_geomean_wql([sum(vs) / len(vs) for vs in by_alias[a].values()]), a),
        )
        pool = [r for r in sorted_results if r.model_alias == winner_alias]
    else:
        pool = list(sorted_results)
    return min(
        pool,
        key=lambda r: (
            r.overall.normalized_pinball_pct is None,
            0.0 if r.overall.normalized_pinball_pct is None else r.overall.normalized_pinball_pct,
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
        "trainedAsOfPacific": format_pacific_iso(art.trained_as_of_utc),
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


def _serialize_leaderboard_entry(res: SeriesModelResult, run_result: BacktestRunResult) -> dict[str, Any]:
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
        "runId": run_result.run_id, "evaluatedUtc": run_result.completed_utc,
        "subsetStartUtc": run_result.spec.subset.start_utc, "subsetEndUtc": run_result.spec.subset.end_utc,
        "savedArtifact": None if res.saved_artifact is None else _serialize_saved_artifact(res.saved_artifact),
        "monteCarlo": None if res.monte_carlo is None else _serialize_mc_summary(res.monte_carlo),
    }


def _series_ids_for_run(run_result: BacktestRunResult) -> list[str]:
    if run_result.results:
        return list(dict.fromkeys(r.series.canonical_id for r in run_result.results))
    return [s.canonical_id for s in run_result.spec.series]


def _serialize_skipped_model(rec: SkippedModelRecord) -> dict[str, Any]:
    return {
        "modelAlias": rec.model_alias, "modelName": rec.model_name,
        "modelKind": rec.model_kind.value, "horizonSeconds": rec.horizon_seconds,
        "reason": rec.reason,
    }


def _serialize_latest_run(
    run_result: BacktestRunResult, series_ids: Sequence[str], *, failed_models: Sequence[str] = (),
) -> dict[str, Any]:
    spec = run_result.spec
    return {
        "runId": run_result.run_id, "specName": spec.name, "specSha256": run_result.spec_sha256,
        "mode": spec.mode.value, "startedUtc": run_result.started_utc, "completedUtc": run_result.completed_utc,
        "startedPacific": format_pacific_iso(run_result.started_utc),
        "completedPacific": format_pacific_iso(run_result.completed_utc),
        "subsetStartUtc": spec.subset.start_utc, "subsetEndUtc": spec.subset.end_utc,
        "seriesIds": list(series_ids), "horizonsSeconds": list(spec.horizons_seconds),
        "targetQuantiles": list(spec.target_quantiles),
        "includePersistenceBaseline": spec.include_persistence_baseline,
        "failedModels": list(failed_models),
        "skippedModels": [_serialize_skipped_model(s) for s in run_result.skipped_models],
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


def _best_pinball_by_series(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    best: dict[str, float | None] = {}
    for row in rows:
        sid = str(row["seriesId"])
        raw_pb = row.get("meanPinballKw")
        pb = float(raw_pb) if isinstance(raw_pb, (int, float)) and not isinstance(raw_pb, bool) else None
        if sid not in best:
            best[sid] = pb
        else:
            cur = best[sid]
            if pb is not None and (cur is None or pb < cur):
                best[sid] = pb
    return best


def _opt_rank_metric(row: Mapping[str, Any], key: str) -> tuple[bool, float]:
    raw = row.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return (False, float(raw))
    return (True, 0.0)


def _opt_float(row: Mapping[str, Any], key: str) -> float | None:
    raw = row.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return None


def _best_balanced_leaderboard_model(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[str, float | None, float | None] | None:
    if not rows:
        return None
    wql_by: dict[str, dict[str, list[float]]] = {}
    cov_by: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        alias, sid = str(r["modelAlias"]), str(r["seriesId"])
        wql, cov = _opt_float(r, "normalizedPinballPct"), _opt_float(r, "coveragePct")
        if wql is not None and wql >= 0.0:
            wql_by.setdefault(alias, {}).setdefault(sid, []).append(wql)
        if cov is not None:
            cov_by.setdefault(alias, {}).setdefault(sid, []).append(cov)
    if wql_by:
        max_s = max(len(m) for m in wql_by.values())
        alias = min(
            (a for a, m in wql_by.items() if len(m) == max_s),
            key=lambda a: (_geomean_wql([sum(vs) / len(vs) for vs in wql_by[a].values()]), a),
        )
        best_wql: float | None = _geomean_wql([sum(vs) / len(vs) for vs in wql_by[alias].values()])
    else:
        best_row = min(rows, key=lambda r: (*_opt_rank_metric(r, "meanPinballKw"), str(r["modelAlias"])))
        alias, best_wql = str(best_row["modelAlias"]), None
    c_map = cov_by.get(alias, {})
    avg_cov = (sum(sum(vs) / len(vs) for vs in c_map.values()) / len(c_map)) if c_map else None
    return alias, best_wql, avg_cov


def _build_history_point(
    run_result: BacktestRunResult, now_dt: datetime, leaderboard: Sequence[Mapping[str, Any]],
    section_id: str = MODELS_SECTION_ID,
) -> dict[str, Any]:
    return {
        "pointId": f"{run_result.run_id}-{section_id}",
        "timestamp": format_iso_utc(now_dt),
        "metrics": {
            "runId": run_result.run_id, "mode": run_result.spec.mode.value,
            "specName": run_result.spec.name, "modelCount": len({str(r["modelAlias"]) for r in leaderboard}),
            "bestPinballBySeries": _best_pinball_by_series(leaderboard),
        },
    }


def _build_summary_text(
    run_result: BacktestRunResult, leaderboard: Sequence[Mapping[str, Any]],
) -> str:
    best = _best_balanced_leaderboard_model(leaderboard)
    if best is None:
        return f"Run {run_result.run_id} ({run_result.spec.mode.value}): no evaluated results."
    alias, wql, cov = best
    model_count = len({str(r["modelAlias"]) for r in leaderboard})
    wql_str = "n/a" if wql is None else f"{wql:.3f}%"
    cov_str = "n/a" if cov is None else f"{cov:.1f}%"
    return (
        f"Run {run_result.run_id} ({run_result.spec.mode.value}) · "
        f"{model_count} models · best: {alias} (wQL {wql_str}, cov {cov_str})"
    )


_TraceKey = tuple[str, str, int, float]


@dataclass
class _HourlyBucketAcc:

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
    evaluated_slots: int = 0
    shortfall_sum: float = 0.0
    excess_sum: float = 0.0
    max_shortfall: float | None = None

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
                self.evaluated_slots += 1
                self.shortfall_sum += sf
                self.excess_sum += max(0.0, pred_kw - actual_kw)
                self.max_shortfall = sf if self.max_shortfall is None else max(self.max_shortfall, sf)
        if pred_kw is not None:
            self.pred_sum += pred_kw
            self.pred_count += 1
        if is_exc:
            self.exceedance_count += 1
        if abstained:
            self.abstained_count += 1

    def to_dict(self, bucket_start: int) -> dict[str, Any]:
        return {
            "bucketStartUtc": bucket_start, "actualMinKw": round_kw(self.actual_min),
            "actualMeanKw": round_kw(self.actual_sum / self.actual_count) if self.actual_count else None,
            "actualMaxKw": round_kw(self.actual_max), "forecastAtMaxActualKw": round_kw(self.forecast_at_max_actual),
            "forecastMeanKw": round_kw(self.pred_sum / self.pred_count) if self.pred_count else None,
            "exceedanceCount": self.exceedance_count, "abstainedCount": self.abstained_count,
            "slotCount": self.slot_count, "evaluatedSlots": self.evaluated_slots,
            "shortfallSumKw": round_kw(self.shortfall_sum), "excessSumKw": round_kw(self.excess_sum),
            "maxShortfallKw": round_kw(self.max_shortfall),
        }


@dataclass
class _TraceAcc:

    bucket_seconds: int = 3600
    keep_detail: bool = True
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
        if self.keep_detail:
            self._record_detail(target_utc, actual_kw, pred_kw, base_kw, is_exc)
        bucket_start = ((target_utc - INTERVAL_SECONDS) // self.bucket_seconds) * self.bucket_seconds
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
            "tsUtc": target_utc, "actualKw": round_kw(actual_kw), "forecastKw": round_kw(pred_kw),
            "baselineKw": round_kw(base_kw), "isExceedance": is_exc,
        }
        entry = (target_utc, self.seq, pt)
        if len(self.detail_heap) < MAX_DETAIL_POINTS:
            heapq.heappush(self.detail_heap, entry)
        elif (target_utc, self.seq) > (self.detail_heap[0][0], self.detail_heap[0][1]):
            heapq.heapreplace(self.detail_heap, entry)

    def _record_exceedance(self, target_utc: int, actual_kw: float, pred_kw: float) -> None:
        self.total_exceedances += 1
        shortfall = actual_kw - pred_kw
        marker = {
            "tsUtc": target_utc, "actualKw": round_kw(actual_kw),
            "forecastKw": round_kw(pred_kw), "shortfallKw": round_kw(shortfall),
        }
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
            "horizonSeconds": horizon_s, "targetQuantile": quantile, "bucketSeconds": self.bucket_seconds,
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
    horizon_s = int(row["horizon_seconds"])
    key: _TraceKey = (row["series_id"], row["model_alias"], horizon_s, quantile)
    acc = accumulators.get(key)
    if acc is None:
        acc = _TraceAcc(bucket_seconds=trace_bucket_seconds(horizon_s), keep_detail=include_detail_tail(horizon_s))
        accumulators[key] = acc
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


def extract_traces_from_csv(path: Path | str | None) -> list[dict[str, Any]]:
    resolved = None if path is None else Path(path)
    return _extract_traces_from_csv(resolved)


def write_traces_file(traces: Sequence[Mapping[str, Any]], out_path: Path | str) -> Path:
    target = Path(out_path)
    atomic_write_text(target, json.dumps(list(traces), separators=(",", ":"), allow_nan=False) + "\n")
    return target


def load_traces_file(path: Path | str | None) -> list[dict[str, Any]] | None:
    if path is None:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or any(not isinstance(item, Mapping) for item in raw):
        raise ValueError(f"Invalid traces JSON list in {target}")
    return [dict(item) for item in raw]


def _validate_snapshot_inputs(
    run_result: object, clock: object, previous_snapshot: object, merge_leaderboard: object,
) -> datetime:
    if not isinstance(run_result, BacktestRunResult):
        raise TypeError(f"run_result must be BacktestRunResult, got {type(run_result).__name__}")
    if not isinstance(clock, Clock):
        raise TypeError(f"clock must be Clock, got {type(clock).__name__}")
    if previous_snapshot is not None and not isinstance(previous_snapshot, Mapping):
        raise TypeError(f"previous_snapshot must be Mapping or None, got {type(previous_snapshot).__name__}")
    if not isinstance(merge_leaderboard, bool):
        raise TypeError(f"merge_leaderboard must be bool, got {type(merge_leaderboard).__name__}")
    return require_utc(clock.now_utc(), "clock.now_utc()")


def _subset_matches_previous(run_result: BacktestRunResult, previous_snapshot: Mapping[str, Any] | None) -> bool:
    if run_result.spec.mode is RunMode.MONTE_CARLO or previous_snapshot is None:
        return False
    prev_payload = previous_snapshot.get("payload")
    prev_latest = prev_payload.get("latestRun") if isinstance(prev_payload, Mapping) else None
    if not isinstance(prev_latest, Mapping) or prev_latest.get("mode") == RunMode.MONTE_CARLO.value:
        return False
    prev_start, prev_end = prev_latest.get("subsetStartUtc"), prev_latest.get("subsetEndUtc")
    if isinstance(prev_start, bool) or isinstance(prev_end, bool):
        return False
    return prev_start == run_result.spec.subset.start_utc and prev_end == run_result.spec.subset.end_utc


def _slice_key_from_dict(item: Mapping[str, Any]) -> _TraceKey | None:
    sid, alias = item.get("seriesId"), item.get("modelAlias")
    hz, q = item.get("horizonSeconds"), item.get("targetQuantile")
    if not (isinstance(sid, str) and sid and isinstance(alias, str) and alias):
        return None
    if not isinstance(hz, int) or isinstance(hz, bool) or hz <= 0:
        return None
    if not isinstance(q, (int, float)) or isinstance(q, bool) or not math.isfinite(float(q)):
        return None
    return (sid, alias, hz, float(q))


def _leaderboard_dict_sort_key(row: Mapping[str, Any]) -> tuple[str, int, float, bool, float, str]:
    pb = row.get("meanPinballKw")
    pb_val = float(pb) if isinstance(pb, (int, float)) and not isinstance(pb, bool) else None
    return (
        str(row["seriesId"]), int(row["horizonSeconds"]), float(row["targetQuantile"]),
        pb_val is None, 0.0 if pb_val is None else pb_val, str(row["modelAlias"]),
    )


def _trace_dict_sort_key(row: Mapping[str, Any]) -> _TraceKey:
    return (str(row["seriesId"]), str(row["modelAlias"]), int(row["horizonSeconds"]), float(row["targetQuantile"]))


def _merge_by_slice_key(
    current: Sequence[dict[str, Any]],
    previous: object,
    *,
    sort_key: Callable[[Mapping[str, Any]], Any],
) -> list[dict[str, Any]]:
    merged: dict[_TraceKey, dict[str, Any]] = {}
    if isinstance(previous, (list, tuple)):
        for item in previous:
            if not isinstance(item, Mapping):
                continue
            key = _slice_key_from_dict(item)
            ok, coerced = _coerce_finite_json(item)
            if key is not None and ok and isinstance(coerced, dict):
                merged[key] = coerced
    for item in current:
        key = _slice_key_from_dict(item)
        if key is not None:
            merged[key] = item
    return sorted(merged.values(), key=sort_key)


def _sanitize_leaderboard_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    art = out.get("savedArtifact")
    if isinstance(art, Mapping) and "gcsUri" in art:
        clean_art = dict(art)
        clean_art.pop("gcsUri", None)
        out["savedArtifact"] = clean_art
    return out


def _backfill_provenance(
    item: Mapping[str, Any], prev_latest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    out = _sanitize_leaderboard_row(item)
    if not isinstance(prev_latest, Mapping):
        return out
    out.setdefault("runId", prev_latest.get("runId"))
    out.setdefault("evaluatedUtc", prev_latest.get("completedUtc"))
    out.setdefault("subsetStartUtc", prev_latest.get("subsetStartUtc"))
    out.setdefault("subsetEndUtc", prev_latest.get("subsetEndUtc"))
    return out


def _carry_forward_missing_models(
    previous_snapshot: Mapping[str, Any] | None,
    missing_models: frozenset[str],
    series_ids: list[str],
    leaderboard: list[dict[str, Any]],
    traces: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    if previous_snapshot is None or not missing_models:
        return series_ids, leaderboard, traces
    prev_payload = previous_snapshot.get("payload")
    if not isinstance(prev_payload, Mapping):
        return series_ids, leaderboard, traces
    prev_latest = prev_payload.get("latestRun")
    prev_lb = [
        _backfill_provenance(dict(r), prev_latest)
        for r in (prev_payload.get("leaderboard") or ())
        if isinstance(r, Mapping) and str(r.get("modelAlias", "")) in missing_models
    ]
    prev_tr = [
        dict(t)
        for t in (prev_payload.get("traces") or ())
        if isinstance(t, Mapping) and str(t.get("modelAlias", "")) in missing_models
    ]
    merged_lb = _merge_by_slice_key(leaderboard, prev_lb, sort_key=_leaderboard_dict_sort_key)
    merged_tr = _merge_by_slice_key(traces, prev_tr, sort_key=_trace_dict_sort_key)
    merged_series = list(dict.fromkeys([*series_ids, *(str(r["seriesId"]) for r in merged_lb)]))
    return merged_series, merged_lb, merged_tr


def _apply_leaderboard_merge(
    run_result: BacktestRunResult,
    previous_snapshot: Mapping[str, Any] | None,
    series_ids: list[str],
    leaderboard: list[dict[str, Any]],
    traces: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    if previous_snapshot is None or not _subset_matches_previous(run_result, previous_snapshot):
        return series_ids, leaderboard, traces
    prev_payload = previous_snapshot["payload"]
    prev_latest = prev_payload.get("latestRun")
    prev_lb = [
        _backfill_provenance(dict(r), prev_latest)
        for r in (prev_payload.get("leaderboard") or ())
        if isinstance(r, Mapping)
    ]
    merged_lb = _merge_by_slice_key(leaderboard, prev_lb, sort_key=_leaderboard_dict_sort_key)
    merged_tr = _merge_by_slice_key(traces, prev_payload.get("traces"), sort_key=_trace_dict_sort_key)
    merged_series = list(dict.fromkeys([*series_ids, *(str(r["seriesId"]) for r in merged_lb)]))
    return merged_series, merged_lb, merged_tr


def _merge_snapshot_tables(
    run_result: BacktestRunResult,
    previous_snapshot: Mapping[str, Any] | None,
    series_ids: list[str],
    leaderboard: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    *,
    merge_leaderboard: bool,
    failed_models: tuple[str, ...],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    if merge_leaderboard:
        series_ids, leaderboard, traces = _apply_leaderboard_merge(
            run_result, previous_snapshot, series_ids, leaderboard, traces,
        )
    if failed_models:
        series_ids, leaderboard, traces = _carry_forward_missing_models(
            previous_snapshot, frozenset(failed_models), series_ids, leaderboard, traces,
        )
    return series_ids, leaderboard, traces


def _build_snapshot_payload(
    run_result: BacktestRunResult,
    series_ids: list[str],
    sorted_results: list[SeriesModelResult],
    leaderboard: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    previous_snapshot: Mapping[str, Any] | None,
    failed_models: tuple[str, ...],
) -> dict[str, Any]:
    recent_entry = _serialize_recent_run_entry(run_result, series_ids, sorted_results, _best_result(sorted_results))
    payload: dict[str, Any] = {
        "schemaVersion": MODELS_SCHEMA_VERSION, "timezone": CANONICAL_TIMEZONE,
        "latestRun": _serialize_latest_run(run_result, series_ids, failed_models=failed_models),
        "leaderboard": leaderboard, "traces": traces,
        "skippedModels": [_serialize_skipped_model(s) for s in run_result.skipped_models],
        "monteCarloDistributions": [_serialize_mc_distribution(r) for r in sorted_results if r.monte_carlo is not None],
        "recentRuns": _merge_recent_runs(recent_entry, previous_snapshot),
    }
    if len(run_result.spec.horizons_seconds) == 1:
        hz = run_result.spec.horizons_seconds[0]
        payload["horizonSeconds"] = hz
        payload["horizonSlug"] = format_horizon_slug(hz)
    return payload


def _resolve_raw_traces(
    precomputed_traces: Sequence[Mapping[str, Any]] | None,
    predictions_csv_path: Path | str | None,
    run_result: BacktestRunResult,
) -> list[dict[str, Any]]:
    if precomputed_traces is not None:
        return [dict(t) for t in precomputed_traces]
    return _extract_traces_from_csv(_resolve_predictions_path(predictions_csv_path, run_result))


def build_models_snapshot(
    run_result: BacktestRunResult, clock: Clock, *,
    predictions_csv_path: Path | str | None = None,
    precomputed_traces: Sequence[Mapping[str, Any]] | None = None,
    previous_snapshot: Mapping[str, Any] | None = None, merge_leaderboard: bool = False,
    failed_models: Sequence[str] = (), section_id: str = MODELS_SECTION_ID,
) -> dict[str, Any]:
    now_dt = _validate_snapshot_inputs(run_result, clock, previous_snapshot, merge_leaderboard)
    sorted_results = sorted(run_result.results, key=_leaderboard_sort_key)
    failed_tuple = tuple(dict.fromkeys(str(m) for m in failed_models if str(m).strip()))
    raw_traces = _resolve_raw_traces(precomputed_traces, predictions_csv_path, run_result)
    series_ids, leaderboard, traces = _merge_snapshot_tables(
        run_result, previous_snapshot, _series_ids_for_run(run_result),
        [_serialize_leaderboard_entry(r, run_result) for r in sorted_results], raw_traces,
        merge_leaderboard=merge_leaderboard, failed_models=failed_tuple,
    )
    summary = _build_summary_text(run_result, leaderboard)
    if failed_tuple:
        summary = f"{summary} · partial ({len(failed_tuple)} failed)"
    payload = _build_snapshot_payload(run_result, series_ids, sorted_results, leaderboard, traces, previous_snapshot, failed_tuple)
    slug = format_horizon_slug(run_result.spec.horizons_seconds[0]) if len(run_result.spec.horizons_seconds) == 1 else ""
    title = MODELS_TITLE if section_id == MODELS_SECTION_ID or not slug else f"{MODELS_TITLE} ({slug})"
    return {
        "schemaVersion": MODELS_SCHEMA_VERSION, "sectionId": section_id, "category": MODELS_CATEGORY, "title": title,
        "generatedAt": format_iso_utc(now_dt), "status": "ok" if leaderboard else "pending",
        "freshnessMaxAgeSeconds": MODELS_FRESHNESS_SECONDS, "summary": summary,
        "payload": payload, "history": [_build_history_point(run_result, now_dt, leaderboard, section_id)],
    }


def _fmt_opt(value: float | None, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def _format_markdown_row(res: SeriesModelResult) -> str:
    s = res.overall
    return (
        f"| `{res.model_alias}` | `{res.series.canonical_id}` | {res.horizon_seconds}s | {res.target_quantile:g} | "
        f"{_fmt_opt(s.mean_pinball_kw, '.4f')} | {_fmt_opt(s.normalized_pinball_pct, '.3f')} | "
        f"{_fmt_opt(s.pinball_skill_score, '+.4f')} | {_fmt_opt(s.coverage_pct, '.2f')} | "
        f"{_fmt_opt(s.max_shortfall_kw, '.2f')} | {_fmt_opt(s.abstention_rate_pct, '.2f')} | {s.compute.predict_seconds:.3f} |"
    )


def _partial_run_line(failed_shards: Sequence[str], missing_models: Sequence[str]) -> str | None:
    if not failed_shards and not missing_models:
        return None
    shards_s = ", ".join(f"`{s}`" for s in failed_shards) or "(none)"
    models_s = ", ".join(f"`{m}`" for m in missing_models) or "(none)"
    return f"⚠️ **Partial run:** failed shards {shards_s}; carried-forward/stale models: {models_s}"


def _markdown_notes(
    run_result: BacktestRunResult,
    selected_reasons: Mapping[str, Sequence[str]] | None,
    skipped_models: Sequence[str],
    failed_shards: Sequence[str],
    missing_models: Sequence[str],
) -> list[str]:
    notes: list[str] = []
    partial_line = _partial_run_line(failed_shards, missing_models)
    if partial_line is not None:
        notes.append(partial_line)
    if selected_reasons:
        notes.append("Selected (incremental): " + ", ".join(f"`{k}` ({'+'.join(v)})" for k, v in selected_reasons.items()))
    if skipped_models:
        notes.append("Skipped (up-to-date): " + ", ".join(f"`{m}`" for m in skipped_models))
    if run_result.skipped_models:
        notes.append(
            "Skipped (incompatible): "
            + ", ".join(f"`{s.model_alias}` ({s.horizon_seconds}s: {s.reason})" for s in run_result.skipped_models)
        )
    return notes


def format_run_markdown(
    run_result: BacktestRunResult, *,
    selected_reasons: Mapping[str, Sequence[str]] | None = None,
    skipped_models: Sequence[str] = (),
    failed_shards: Sequence[str] = (),
    missing_models: Sequence[str] = (),
) -> str:
    if not isinstance(run_result, BacktestRunResult):
        raise TypeError(f"run_result must be BacktestRunResult, got {type(run_result).__name__}")
    start_iso = format_iso_utc(datetime.fromtimestamp(run_result.spec.subset.start_utc, tz=timezone.utc))
    end_iso = format_iso_utc(datetime.fromtimestamp(run_result.spec.subset.end_utc, tz=timezone.utc))
    lines = [
        f"### Backtest Summary — `{run_result.run_id}` (`{run_result.spec.mode.value}`)", "",
        f"Window: `{start_iso}` → `{end_iso}` · Spec: `{run_result.spec.name}`",
        *_markdown_notes(run_result, selected_reasons, skipped_models, failed_shards, missing_models),
        "",
        "| Model | Series | Horizon | Quantile | Mean Pinball (kW) | Norm Pinball (%) | Skill vs Persistence | Coverage (%) | Max Shortfall (kW) | Abstention (%) | Predict (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_format_markdown_row(res) for res in sorted(run_result.results, key=_leaderboard_sort_key)),
    ]
    return "\n".join(lines) + "\n"


def _slim_trace_stub(trace: Mapping[str, Any], trace_path: str) -> dict[str, Any]:
    return {
        "seriesId": trace["seriesId"], "modelAlias": trace["modelAlias"],
        "horizonSeconds": trace["horizonSeconds"], "targetQuantile": trace["targetQuantile"],
        "bucketSeconds": trace.get("bucketSeconds", 3600),
        "detailTail": [], "hourly": [], "exceedances": [],
        "totalExceedances": trace.get("totalExceedances", 0),
        "exceedancesTruncated": bool(trace.get("exceedancesTruncated", False)),
        "tracePath": trace_path,
    }


def split_models_traces(
    snapshot: Mapping[str, Any], *, shard_section_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    sec_id = shard_section_id or str(snapshot["sectionId"])
    payload = dict(snapshot["payload"])
    slim_traces: list[dict[str, Any]] = []
    shards: dict[str, dict[str, Any]] = {}
    for item in payload.get("traces", ()):
        tr = dict(item)
        has_inline = bool(tr.get("detailTail") or tr.get("hourly") or tr.get("exceedances"))
        if isinstance(tr.get("tracePath"), str) and not has_inline:
            slim_traces.append(tr)
            continue
        tr.pop("tracePath", None)
        fname = build_trace_filename(
            sec_id, str(tr["modelAlias"]), str(tr["seriesId"]), f"q{float(tr['targetQuantile']):g}",
        )
        shards[fname] = tr
        slim_traces.append(_slim_trace_stub(tr, f"{TRACE_DATA_DIR}/{fname}"))
    payload["traces"] = slim_traces
    return {**snapshot, "payload": payload}, shards


def write_trace_shards(shards: Mapping[str, Mapping[str, Any]], traces_dir: Path | str) -> tuple[Path, ...]:
    root = Path(traces_dir)
    written: list[Path] = []
    for fname, shard in shards.items():
        ok, normalized = _coerce_finite_json(shard)
        if not ok:
            raise ValueError(f"trace shard {fname!r} must contain only finite JSON-serializable values")
        rendered = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        written.append(atomic_write_text(root / fname, rendered))
    return tuple(written)


def write_models_snapshot(snapshot: Mapping[str, Any], path: Path | str) -> Path:
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"snapshot must be a Mapping, got {type(snapshot).__name__}")
    ok, normalized = _coerce_finite_json(snapshot)
    if not ok:
        raise ValueError("snapshot must contain only finite JSON-serializable values")
    rendered = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return atomic_write_text(path, rendered)
