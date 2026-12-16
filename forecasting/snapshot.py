from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS, align_5m_floor, to_epoch_utc
from forecasting.base import ContextLoader
from forecasting.boundaries import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ForecastLogStore,
    IssuedForecastRecord,
)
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


def _ratio_label(target_quantile: float) -> str:
    excess_weight = round(1.0 - target_quantile, 12)
    ratio = target_quantile / excess_weight
    return f"{round(ratio)}:1" if abs(ratio - round(ratio)) < 1e-6 else f"{ratio:.2f}:1"


def _serialize_objective(target_quantile: float) -> dict[str, Any]:
    excess_weight = round(1.0 - target_quantile, 12)
    return {
        "name": "asymmetric_pinball_loss", "quantile": target_quantile,
        "shortfallWeight": target_quantile, "excessWeight": excess_weight,
        "ratioLabel": _ratio_label(target_quantile), "unit": "kW", "lowerIsBetter": True,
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
            "targetQuantile": s.quantile if s.forecaster_id is not None else None,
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
    bucket_q = next((s.quantile for s in reversed(bucket_slots) if s.forecaster_id is not None), None)
    return {
        "bucketStartUtc": bucket_start,
        "actualMinKw": min(actual_vals) if actual_vals else None,
        "actualMeanKw": (sum(actual_vals) / len(actual_vals)) if actual_vals else None,
        "actualMaxKw": max(actual_vals) if actual_vals else None,
        "forecastAtMaxActualKw": None if peak_slot is None else peak_slot.predicted_kw,
        "forecastMeanKw": (sum(pred_vals) / len(pred_vals)) if pred_vals else None,
        "forecasterId": fc_id,
        "targetQuantile": bucket_q,
        "exceedanceCount": sum(1 for s in bucket_slots if s.is_exceedance),
        "abstainedCount": sum(1 for s in bucket_slots if s.abstained),
        "slotCount": len(bucket_slots),
    }


def _build_hourly_30d(slots: Sequence[EvaluatedSlot]) -> list[dict[str, Any]]:
    buckets: dict[int, list[EvaluatedSlot]] = {}
    for slot in slots:
        if slot.actual_kw is None and slot.predicted_kw is None:
            continue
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


def _select_records_by_target(
    records: Sequence[IssuedForecastRecord], preferred_quantile: float
) -> dict[int, IssuedForecastRecord]:
    selected: dict[int, IssuedForecastRecord] = {}
    for rec in records:
        existing = selected.get(rec.target_utc)
        if existing is None:
            selected[rec.target_utc] = rec
        elif rec.target_quantile == preferred_quantile and existing.target_quantile != preferred_quantile:
            selected[rec.target_utc] = rec
        elif existing.target_quantile != preferred_quantile and rec.issued_at_utc >= existing.issued_at_utc:
            selected[rec.target_utc] = rec
    return selected


def _detect_objective_transitions(slots: Sequence[EvaluatedSlot]) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    prev_q: float | None = None
    for slot in slots:
        if slot.forecaster_id is None:
            continue
        if prev_q is not None and slot.quantile != prev_q:
            transitions.append({
                "tsUtc": slot.target_utc,
                "fromQuantile": prev_q,
                "toQuantile": slot.quantile,
                "fromRatioLabel": _ratio_label(prev_q),
                "toRatioLabel": _ratio_label(slot.quantile),
            })
        prev_q = slot.quantile
    return transitions


def _merge_objective_transitions(per_series: Sequence[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    by_pair: dict[tuple[float, float], dict[str, Any]] = {}
    for items in per_series:
        for tr in items:
            key = (float(tr["fromQuantile"]), float(tr["toQuantile"]))
            prior = by_pair.get(key)
            if prior is None or int(tr["tsUtc"]) < int(prior["tsUtc"]):
                by_pair[key] = tr
    return sorted(by_pair.values(), key=lambda t: int(t["tsUtc"]))


def _serialize_series_payload(
    target: CanonicalSeriesTarget, latest_actual_utc: int | None, slots: tuple[Any, ...], as_of_utc: int,
) -> dict[str, Any]:
    windows = compute_trailing_windows(slots, end_utc=as_of_utc)
    exceedances, total_exc, truncated = _build_exceedances_30d(slots)
    return {
        "seriesId": target.series_id, "source": target.series.source,
        "level": target.series.level, "key": target.series.key,
        "label": target.label, "shortLabel": target.short_label,
        "latestActualUtc": latest_actual_utc, "referenceMeanActualKw": windows["30d"].reference_mean_actual_kw,
        "windows": {k: _serialize_window(v) for k, v in windows.items()},
        "detail24h": _build_detail_24h(slots, as_of_utc),
        "hourly30d": _build_hourly_30d(slots),
        "exceedances30d": exceedances, "totalExceedances30d": total_exc, "exceedancesTruncated": truncated,
    }


def _build_series_payload(
    target: CanonicalSeriesTarget, forecast_log: ForecastLogStore, context_loader: ContextLoader,
    as_of_utc: int, window_days: int, horizon_seconds: int, target_quantile: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    window_seconds = window_days * 86400
    start_target = as_of_utc - window_seconds + INTERVAL_SECONDS
    ctx = context_loader.load_context(target.series, as_of_utc, HistorySpec(lookback_seconds=window_seconds))
    actuals_by_ts = {pt.timestamp_utc: pt.load_kw for pt in ctx.target.points}
    latest_actual_utc = max((ts for ts, val in actuals_by_ts.items() if val is not None), default=None)
    records = forecast_log.read_by_target_range(
        target.series_id, start_target, as_of_utc, horizon_seconds=horizon_seconds, target_quantile=None,
    )
    selected = _select_records_by_target(records, target_quantile)
    timestamps = tuple(range(start_target, as_of_utc + 1, INTERVAL_SECONDS))
    slots = evaluate_slots(
        timestamps, actuals_by_ts, selected,
        horizon_seconds=horizon_seconds, quantile=target_quantile, use_record_quantile=True,
    )
    return _serialize_series_payload(target, latest_actual_utc, slots, as_of_utc), _detect_objective_transitions(slots)


def _build_summary_text(active: ActiveForecasterEntry | None, series_payloads: Sequence[dict[str, Any]]) -> str:
    if active is None:
        return "Awaiting initial active forecaster schedule."
    parts: list[str] = []
    for item in series_payloads:
        cov = item["windows"]["30d"]["coveragePct"]
        parts.append(f"{item['shortLabel']} {'n/a' if cov is None else f'{cov:.1f}%'}")
    return f"Active: {active.forecaster_id} · 30d coverage: {' | '.join(parts)}"


def _build_history_point(
    now_dt: datetime, as_of_utc: int, active: ActiveForecasterEntry, quantile: float, series_payloads: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    pt_date = datetime.fromtimestamp(as_of_utc, tz=timezone.utc).astimezone(PACIFIC_ZONE).date().isoformat()
    series_metrics = {
        item["seriesId"]: {
            "coverage30dPct": item["windows"]["30d"]["coveragePct"],
            "coverage24hPct": item["windows"]["24h"]["coveragePct"],
            "pinball30dKw": item["windows"]["30d"]["meanPinballKw"],
            "pinball30dPct": item["windows"]["30d"]["normalizedPinballPct"],
            "pinball24hKw": item["windows"]["24h"]["meanPinballKw"],
        }
        for item in series_payloads
    }
    return {
        "pointId": f"{pt_date}-{ACTIVE_MODEL_SECTION_ID}",
        "timestamp": format_iso_utc(now_dt),
        "metrics": {
            "activeForecasterId": active.forecaster_id,
            "targetQuantile": quantile,
            "asOfUtc": as_of_utc,
            "series": series_metrics,
        },
    }


def _assemble_snapshot(
    now_dt: datetime, as_of_utc: int, horizon: int, quantile: float, days: int,
    entries: Sequence[ActiveForecasterEntry], active: ActiveForecasterEntry | None,
    series_payloads: Sequence[dict[str, Any]], objective_transitions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schemaVersion": ACTIVE_MODEL_SCHEMA_VERSION, "timezone": CANONICAL_TIMEZONE,
        "horizonSeconds": horizon, "targetQuantile": quantile, "windowDays": days, "asOfUtc": as_of_utc,
        "objective": _serialize_objective(quantile),
        "objectiveTransitions": list(objective_transitions),
        "activeForecaster": None if active is None else _serialize_entry(active),
        "timeline": [_serialize_entry(e) for e in entries], "series": list(series_payloads),
    }
    return {
        "schemaVersion": ACTIVE_MODEL_SCHEMA_VERSION, "sectionId": ACTIVE_MODEL_SECTION_ID,
        "category": ACTIVE_MODEL_CATEGORY, "title": ACTIVE_MODEL_TITLE,
        "generatedAt": format_iso_utc(now_dt), "status": "pending" if active is None else "ok",
        "freshnessMaxAgeSeconds": ACTIVE_MODEL_FRESHNESS_SECONDS,
        "summary": _build_summary_text(active, series_payloads), "payload": payload,
        "history": [] if active is None else [_build_history_point(now_dt, as_of_utc, active, quantile, series_payloads)],
    }


def build_active_model_snapshot(
    schedule_store: ForecasterScheduleStore,
    forecast_log: ForecastLogStore,
    context_loader: ContextLoader,
    clock: Clock,
    *,
    targets: Sequence[CanonicalSeriesTarget] = CANONICAL_BENCHMARK_TARGETS,
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
    target_quantile: float = CANONICAL_TARGET_QUANTILE,
    window_days: int = 30,
) -> dict[str, Any]:
    target_tuple = tuple(targets)
    if not target_tuple or not all(isinstance(t, CanonicalSeriesTarget) for t in target_tuple):
        raise ValueError("targets must be a non-empty sequence of CanonicalSeriesTarget")
    horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    quantile = require_quantile(target_quantile)
    days = require_pos_int(window_days, "window_days")
    now_dt = require_utc(clock.now_utc(), "clock.now_utc()")
    as_of_utc = align_5m_floor(to_epoch_utc(now_dt))
    built = [
        _build_series_payload(t, forecast_log, context_loader, as_of_utc, days, horizon, quantile)
        for t in target_tuple
    ]
    series_payloads = [item[0] for item in built]
    transitions = _merge_objective_transitions([item[1] for item in built])
    return _assemble_snapshot(
        now_dt, as_of_utc, horizon, quantile, days,
        schedule_store.list_entries(), schedule_store.active_at(as_of_utc), series_payloads, transitions,
    )
