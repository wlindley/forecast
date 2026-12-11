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
import math
from typing import Any, Final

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


