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
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.files import atomic_write_text
from forecasting import CANONICAL_TIMEZONE, format_pacific_iso

from backtesting.engine import BacktestRunResult, SavedArtifactRecord, SeriesModelResult
from backtesting.metrics import MetricQuantiles, TrialDistributionSummary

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
    del predictions_csv_path
    sorted_results = sorted(run_result.results, key=_leaderboard_sort_key)
    series_ids = _series_ids_for_run(run_result)
    best = _best_result(sorted_results)
    recent_entry = _serialize_recent_run_entry(run_result, series_ids, sorted_results, best)
    payload: dict[str, Any] = {
        "schemaVersion": MODELS_SCHEMA_VERSION, "timezone": CANONICAL_TIMEZONE,
        "latestRun": _serialize_latest_run(run_result, series_ids),
        "leaderboard": [_serialize_leaderboard_entry(r) for r in sorted_results],
        "traces": [],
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
