"""Status-page `active_model` SectionSnapshot JSON builder.

User docs:
    Call `build_active_model_snapshot(schedule_store, forecast_log,
    context_loader, clock)` to emit a schema-v1 `SectionSnapshot`-compatible
    JSON dictionary containing the active-forecaster timeline, exact 5-minute
    trailing `1h`/`24h`/`30d` objective & coverage summaries, adaptive Option A
    chart data (`detail24h`, `hourly30d`, capped `exceedances30d`), and a
    compact daily history point.

Maintainer docs:
    Depends only on stdlib, `forecast_common`, `forecast_data`, and core
    `forecasting` modules—never imports `status_page` (preserving the package
    DAG in `quality/contract/layers.json`). End-to-end contract tests validate
    the emitted JSON directly via `status_page.models.SectionSnapshot.from_dict`.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS, align_5m_floor, to_epoch_utc
from forecasting.base import ContextLoader
from forecasting.boundaries import ActiveForecasterEntry, ForecasterScheduleStore, ForecastLogStore
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    CANONICAL_TIMEZONE,
    PACIFIC_ZONE,
    CanonicalSeriesTarget,
)
from forecasting.models import HistorySpec, require_aligned_span, require_quantile
from forecasting.scoring import EvaluatedSlot, WindowScoreSummary, compute_trailing_windows, evaluate_slots

ACTIVE_MODEL_SCHEMA_VERSION: Final[int] = 1
ACTIVE_MODEL_SECTION_ID: Final[str] = "active_model"
ACTIVE_MODEL_CATEGORY: Final[str] = "forecasting"
ACTIVE_MODEL_TITLE: Final[str] = "Active Forecaster"
ACTIVE_MODEL_FRESHNESS_SECONDS: Final[int] = 129600
MAX_EXCEEDANCE_MARKERS: Final[int] = 250


def _serialize_entry(entry: ActiveForecasterEntry) -> dict[str, Any]:
    return {
        "forecasterId": entry.forecaster_id,
        "modelName": entry.model_name,
        "modelVersion": entry.model_version,
        "effectiveFromUtc": entry.effective_from_utc,
        "effectiveFromPacific": entry.effective_from_pacific,
        "recordedAtUtc": entry.recorded_at_utc,
        "artifactId": entry.artifact_id,
        "reason": entry.reason,
    }


def _serialize_objective(target_quantile: float) -> dict[str, Any]:
    excess_weight = round(1.0 - target_quantile, 12)
    ratio = target_quantile / excess_weight
    ratio_label = f"{round(ratio)}:1" if abs(ratio - round(ratio)) < 1e-6 else f"{ratio:.2f}:1"
    return {
        "name": "asymmetric_pinball_loss", "quantile": target_quantile,
        "shortfallWeight": target_quantile, "excessWeight": excess_weight,
        "ratioLabel": ratio_label, "unit": "kW", "lowerIsBetter": True,
    }


def _serialize_window(summary: WindowScoreSummary) -> dict[str, Any]:
    return {
        "windowKey": summary.window_key, "windowSeconds": summary.window_seconds,
        "startUtc": summary.start_utc, "endUtc": summary.end_utc,
        "totalSlots": summary.total_slots, "scoredSlots": summary.scored_slots,
        "evaluatedSlots": summary.evaluated_slots, "abstainedSlots": summary.abstained_slots,
        "missingActualSlots": summary.missing_actual_slots, "coveredSlots": summary.covered_slots,
        "exceedanceCount": summary.exceedance_count, "coveragePct": summary.coverage_pct,
        "abstentionRatePct": summary.abstention_rate_pct, "meanPinballKw": summary.mean_pinball_kw,
        "normalizedPinballPct": summary.normalized_pinball_pct, "meanExcessKw": summary.mean_excess_kw,
        "meanExcessPct": summary.mean_excess_pct, "maxShortfallKw": summary.max_shortfall_kw,
        "meanActualKw": summary.mean_actual_kw,
    }


def _build_detail_24h(slots: Sequence[EvaluatedSlot], as_of_utc: int) -> list[dict[str, Any]]:
    cutoff = as_of_utc - 86400
    return [
        {
            "tsUtc": s.target_utc, "actualKw": s.actual_kw, "forecastKw": s.predicted_kw,
            "forecasterId": s.forecaster_id, "isExceedance": s.is_exceedance,
        }
        for s in slots
        if s.target_utc > cutoff and (s.actual_kw is not None or s.predicted_kw is not None)
    ]


def _summarize_hourly_bucket(bucket_start: int, bucket_slots: Sequence[EvaluatedSlot]) -> dict[str, Any]:
    actual_slots = [s for s in bucket_slots if s.actual_kw is not None]
    pred_vals = [s.predicted_kw for s in bucket_slots if s.predicted_kw is not None]
    actual_vals = [s.actual_kw for s in actual_slots if s.actual_kw is not None]
    peak_slot = (
        max(actual_slots, key=lambda s: (s.actual_kw if s.actual_kw is not None else float("-inf"), s.shortfall_kw or 0.0))
        if actual_slots else None
    )
    fc_id = next((s.forecaster_id for s in reversed(bucket_slots) if s.forecaster_id is not None), None)
    return {
        "bucketStartUtc": bucket_start,
        "actualMinKw": min(actual_vals) if actual_vals else None,
        "actualMeanKw": (sum(actual_vals) / len(actual_vals)) if actual_vals else None,
        "actualMaxKw": max(actual_vals) if actual_vals else None,
        "forecastAtMaxActualKw": None if peak_slot is None else peak_slot.predicted_kw,
        "forecastMeanKw": (sum(pred_vals) / len(pred_vals)) if pred_vals else None,
        "forecasterId": fc_id,
        "exceedanceCount": sum(1 for s in bucket_slots if s.is_exceedance),
        "abstainedCount": sum(1 for s in bucket_slots if s.abstained),
        "slotCount": len(bucket_slots),
    }


def _build_hourly_30d(slots: Sequence[EvaluatedSlot]) -> list[dict[str, Any]]:
    buckets: dict[int, list[EvaluatedSlot]] = {}
    for slot in slots:
        if slot.actual_kw is None and slot.predicted_kw is None:
            continue
        # Half-open (bucket_start, bucket_start + 3600] maps hour-aligned windows into 12-slot buckets.
        bucket_start = ((slot.target_utc - INTERVAL_SECONDS) // 3600) * 3600
        buckets.setdefault(bucket_start, []).append(slot)
    return [_summarize_hourly_bucket(b_start, buckets[b_start]) for b_start in sorted(buckets)]


def _build_exceedances_30d(slots: Sequence[EvaluatedSlot]) -> tuple[list[dict[str, Any]], int, bool]:
    exceedances = [s for s in slots if s.is_exceedance]
    total = len(exceedances)
    truncated = total > MAX_EXCEEDANCE_MARKERS
    if truncated:
        top = sorted(exceedances, key=lambda s: (-(s.shortfall_kw or 0.0), s.target_utc))[:MAX_EXCEEDANCE_MARKERS]
        selected = sorted(top, key=lambda s: s.target_utc)
    else:
        selected = exceedances
    items = [
        {
            "tsUtc": s.target_utc, "actualKw": s.actual_kw, "forecastKw": s.predicted_kw,
            "shortfallKw": s.shortfall_kw, "forecasterId": s.forecaster_id,
        }
        for s in selected
    ]
    return items, total, truncated

