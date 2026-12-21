from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
import statistics
from typing import Any, Final

from forecast_common import (
    TRACE_DATA_DIR,
    build_trace_filename,
    include_detail_tail,
    round_kw,
    trace_bucket_seconds,
)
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
    format_horizon_slug,
)
from forecasting.models import ForecastContext, HistorySpec, require_aligned_span, require_quantile
from forecasting.scoring import EvaluatedSlot, WindowScoreSummary, compute_trailing_windows, evaluate_slots

ACTIVE_MODEL_SCHEMA_VERSION: Final[int] = 1
ACTIVE_MODEL_SECTION_ID: Final[str] = "active_model"
ACTIVE_MODEL_CATEGORY: Final[str] = "forecasting"
ACTIVE_MODEL_TITLE: Final[str] = "Active Forecaster"
ACTIVE_MODEL_FRESHNESS_SECONDS: Final[int] = 129600
MAX_EXCEEDANCE_MARKERS: Final[int] = 250
MAX_HEADROOM_ENVELOPE_POINTS: Final[int] = 60
_HEADROOM_BUCKET_SECONDS: Final[int] = 43200


def active_model_section_id(horizon_seconds: int) -> str:
    return f"{ACTIVE_MODEL_SECTION_ID}_{format_horizon_slug(horizon_seconds)}"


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


def _build_detail_24h(slots: Sequence[EvaluatedSlot], as_of_utc: int, horizon_seconds: int) -> list[dict[str, Any]]:
    if not include_detail_tail(horizon_seconds):
        return []
    cutoff = as_of_utc - 86400
    return [
        {
            "tsUtc": s.target_utc, "actualKw": round_kw(s.actual_kw), "forecastKw": round_kw(s.predicted_kw),
            "forecasterId": s.forecaster_id, "isExceedance": s.is_exceedance,
        }
        for s in slots
        if s.target_utc > cutoff and (s.actual_kw is not None or s.predicted_kw is not None)
    ]


def _summarize_hourly_bucket(bucket_start: int, bucket_slots: Sequence[EvaluatedSlot]) -> dict[str, Any]:
    actual_slots = [s for s in bucket_slots if s.actual_kw is not None]
    pred_vals = [s.predicted_kw for s in bucket_slots if s.predicted_kw is not None]
    actual_vals = [s.actual_kw for s in actual_slots if s.actual_kw is not None]
    eval_slots = [s for s in bucket_slots if s.actual_kw is not None and s.predicted_kw is not None]
    shortfalls = [s.shortfall_kw for s in eval_slots if s.shortfall_kw is not None]
    excesses = [s.excess_kw for s in eval_slots if s.excess_kw is not None]
    pinballs = [s.pinball_kw for s in eval_slots if s.pinball_kw is not None]
    peak_slot = (
        max(actual_slots, key=lambda s: (s.actual_kw if s.actual_kw is not None else float("-inf"), s.shortfall_kw or 0.0))
        if actual_slots else None
    )
    fc_id = next((s.forecaster_id for s in reversed(bucket_slots) if s.forecaster_id is not None), None)
    return {
        "bucketStartUtc": bucket_start, "actualMinKw": round_kw(min(actual_vals)) if actual_vals else None,
        "actualMeanKw": round_kw(sum(actual_vals) / len(actual_vals)) if actual_vals else None,
        "actualMaxKw": round_kw(max(actual_vals)) if actual_vals else None,
        "forecastAtMaxActualKw": None if peak_slot is None else round_kw(peak_slot.predicted_kw),
        "forecastMeanKw": round_kw(sum(pred_vals) / len(pred_vals)) if pred_vals else None,
        "forecasterId": fc_id, "exceedanceCount": sum(1 for s in bucket_slots if s.is_exceedance),
        "abstainedCount": sum(1 for s in bucket_slots if s.abstained), "slotCount": len(bucket_slots),
        "evaluatedSlots": len(eval_slots), "shortfallSumKw": round_kw(sum(shortfalls)),
        "excessSumKw": round_kw(sum(excesses)),
        "maxShortfallKw": round_kw(max(shortfalls)) if shortfalls else None,
        "pinballSumKw": round_kw(sum(pinballs)),
    }


def _build_hourly_30d(slots: Sequence[EvaluatedSlot], bucket_seconds: int) -> list[dict[str, Any]]:
    buckets: dict[int, list[EvaluatedSlot]] = {}
    for slot in slots:
        if slot.actual_kw is None and slot.predicted_kw is None:
            continue
        bucket_start = ((slot.target_utc - INTERVAL_SECONDS) // bucket_seconds) * bucket_seconds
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
            "tsUtc": s.target_utc, "actualKw": round_kw(s.actual_kw), "forecastKw": round_kw(s.predicted_kw),
            "shortfallKw": round_kw(s.shortfall_kw), "forecasterId": s.forecaster_id,
        }
        for s in selected
    ]
    return items, total, truncated


def _bucket_forward_records(records: Sequence[IssuedForecastRecord], bucket_seconds: int) -> list[dict[str, Any]]:
    grouped: dict[int, list[IssuedForecastRecord]] = {}
    for rec in records:
        b_start = ((rec.target_utc - INTERVAL_SECONDS) // bucket_seconds) * bucket_seconds
        grouped.setdefault(b_start, []).append(rec)
    out: list[dict[str, Any]] = []
    for b_start in sorted(grouped):
        recs = grouped[b_start]
        vals = [r.predicted_kw for r in recs if r.predicted_kw is not None]
        if not vals:
            continue
        out.append({
            "bucketStartUtc": b_start, "forecastMinKw": round_kw(min(vals)),
            "forecastMeanKw": round_kw(sum(vals) / len(vals)), "forecastMaxKw": round_kw(max(vals)),
            "slotCount": len(vals), "forecasterId": recs[-1].forecaster_id,
        })
    return out


def _build_forward_outlook(
    target: CanonicalSeriesTarget, forecast_log: ForecastLogStore,
    as_of_utc: int, horizon_seconds: int, target_quantile: float,
) -> dict[str, Any]:
    start_ts, end_ts = as_of_utc + INTERVAL_SECONDS, as_of_utc + horizon_seconds
    records = forecast_log.read_by_target_range(
        target.series_id, start_ts, end_ts, horizon_seconds=horizon_seconds, target_quantile=target_quantile,
    )
    valid = [r for r in records if r.predicted_kw is not None]
    peak = max(valid, key=lambda r: (r.predicted_kw if r.predicted_kw is not None else float("-inf"), -r.target_utc)) if valid else None
    vals = [r.predicted_kw for r in valid if r.predicted_kw is not None]
    use_fine = include_detail_tail(horizon_seconds)
    bucket_secs = trace_bucket_seconds(horizon_seconds)
    points = (
        [{"tsUtc": r.target_utc, "forecastKw": round_kw(r.predicted_kw), "forecasterId": r.forecaster_id, "originUtc": r.origin_utc} for r in valid]
        if use_fine else []
    )
    return {
        "startUtc": start_ts, "endUtc": end_ts, "resolutionSeconds": INTERVAL_SECONDS if use_fine else bucket_secs,
        "slotCount": len(valid), "latestOriginUtc": max((r.origin_utc for r in valid), default=None),
        "maxForecastKw": None if peak is None else round_kw(peak.predicted_kw),
        "maxForecastUtc": None if peak is None else peak.target_utc,
        "meanForecastKw": round_kw(sum(vals) / len(vals)) if vals else None,
        "points": points, "buckets": [] if use_fine else _bucket_forward_records(valid, bucket_secs),
    }


def _build_series_payload(
    target: CanonicalSeriesTarget, forecast_log: ForecastLogStore, ctx: ForecastContext,
    as_of_utc: int, window_days: int, horizon_seconds: int, target_quantile: float,
) -> dict[str, Any]:
    start_target = as_of_utc - window_days * 86400 + INTERVAL_SECONDS
    actuals_by_ts = {pt.timestamp_utc: pt.load_kw for pt in ctx.target.points}
    latest_actual_utc = max((ts for ts, val in actuals_by_ts.items() if val is not None), default=None)
    records = forecast_log.read_by_target_range(
        target.series_id, start_target, as_of_utc, horizon_seconds=horizon_seconds, target_quantile=target_quantile,
    )
    slots = evaluate_slots(
        tuple(range(start_target, as_of_utc + 1, INTERVAL_SECONDS)),
        actuals_by_ts, {r.target_utc: r for r in records},
        horizon_seconds=horizon_seconds, quantile=target_quantile,
    )
    windows, bucket_secs = compute_trailing_windows(slots, end_utc=as_of_utc), trace_bucket_seconds(horizon_seconds)
    exceedances, total_exc, truncated = _build_exceedances_30d(slots)
    return {
        "seriesId": target.series_id, "source": target.series.source,
        "level": target.series.level, "key": target.series.key,
        "label": target.label, "shortLabel": target.short_label,
        "latestActualUtc": latest_actual_utc, "referenceMeanActualKw": windows["30d"].reference_mean_actual_kw,
        "referenceMeanAbsActualKw": windows["30d"].reference_mean_abs_actual_kw,
        "bucketSeconds": bucket_secs, "windows": {k: _serialize_window(v) for k, v in windows.items()},
        "detail24h": _build_detail_24h(slots, as_of_utc, horizon_seconds),
        "hourly30d": _build_hourly_30d(slots, bucket_secs),
        "exceedances30d": exceedances, "totalExceedances30d": total_exc, "exceedancesTruncated": truncated,
        "forwardOutlook": _build_forward_outlook(target, forecast_log, as_of_utc, horizon_seconds, target_quantile),
    }


def _slim_forward_outlook(outlook: Any) -> dict[str, Any] | None:
    if not isinstance(outlook, Mapping):
        return None
    return {**outlook, "points": [], "buckets": []}


def split_active_model_traces(snapshot: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    sec_id = str(snapshot["sectionId"])
    payload = dict(snapshot["payload"])
    slim_series: list[dict[str, Any]] = []
    shards: dict[str, dict[str, Any]] = {}
    for item in payload.get("series", ()):
        series = dict(item)
        fname = build_trace_filename(sec_id, str(series["seriesId"]))
        shards[fname] = {
            "seriesId": series["seriesId"],
            "bucketSeconds": series.get("bucketSeconds", 3600),
            "detail24h": list(series.get("detail24h", ())),
            "hourly30d": list(series.get("hourly30d", ())),
            "exceedances30d": list(series.get("exceedances30d", ())),
            "totalExceedances30d": series.get("totalExceedances30d", 0),
            "exceedancesTruncated": bool(series.get("exceedancesTruncated", False)),
            "forwardOutlook": series.get("forwardOutlook"),
        }
        slim_series.append({
            **series,
            "detail24h": [],
            "hourly30d": [],
            "exceedances30d": [],
            "forwardOutlook": _slim_forward_outlook(series.get("forwardOutlook")),
            "tracePath": f"{TRACE_DATA_DIR}/{fname}",
        })
    payload["series"] = slim_series
    return {**snapshot, "payload": payload}, shards


def _opt_mean(values: Sequence[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    return (sum(valid) / len(valid)) if valid else None


def _build_blended_windows(series_payloads: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for wkey in ("1h", "24h", "7d", "30d"):
        wins = [s["windows"][wkey] for s in series_payloads if wkey in s["windows"]]
        max_sfs = [w["maxShortfallKw"] for w in wins if w["maxShortfallKw"] is not None]
        out[wkey] = {
            "windowKey": wkey, "seriesCount": len(wins),
            "coveragePct": _opt_mean([w["coveragePct"] for w in wins]),
            "normalizedPinballPct": _opt_mean([w["normalizedPinballPct"] for w in wins]),
            "meanPinballKw": _opt_mean([w["meanPinballKw"] for w in wins]),
            "abstentionRatePct": _opt_mean([w["abstentionRatePct"] for w in wins]),
            "exceedanceCount": sum(int(w["exceedanceCount"]) for w in wins),
            "evaluatedSlots": sum(int(w["evaluatedSlots"]) for w in wins),
            "scoredSlots": sum(int(w["scoredSlots"]) for w in wins),
            "maxShortfallKw": max(max_sfs) if max_sfs else None,
        }
    return out


def _build_summary_text(active: ActiveForecasterEntry | None, series_payloads: Sequence[dict[str, Any]]) -> str:
    if active is None:
        return "Awaiting initial active forecaster schedule."
    parts: list[str] = []
    for item in series_payloads:
        cov = item["windows"]["30d"]["coveragePct"]
        parts.append(f"{item['shortLabel']} {'n/a' if cov is None else f'{cov:.1f}%'}")
    return f"Active: {active.forecaster_id} · 30d coverage: {' | '.join(parts)}"


def _build_history_point(
    now_dt: datetime, as_of_utc: int, active: ActiveForecasterEntry,
    series_payloads: Sequence[dict[str, Any]], section_id: str,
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
        "pointId": f"{pt_date}-{section_id}",
        "timestamp": format_iso_utc(now_dt),
        "metrics": {"activeForecasterId": active.forecaster_id, "asOfUtc": as_of_utc, "series": series_metrics},
    }


def _accumulate_series_headroom(
    series: Mapping[str, Any],
    cutoff_hb: int,
    margins_by_hb: dict[int, dict[str, float]],
    exc_by_hb: dict[int, int],
) -> None:
    scale = series.get("referenceMeanAbsActualKw")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0.0:
        return
    sid = str(series["seriesId"])
    for b in series.get("hourly30d", ()):
        actual_max, fc_at_max = b.get("actualMaxKw"), b.get("forecastAtMaxActualKw")
        if actual_max is None or fc_at_max is None:
            continue
        margin_pct = ((float(actual_max) - float(fc_at_max)) / float(scale)) * 100.0
        if not math.isfinite(margin_pct):
            continue
        hb = (int(b["bucketStartUtc"]) // _HEADROOM_BUCKET_SECONDS) * _HEADROOM_BUCKET_SECONDS
        if hb < cutoff_hb:
            continue
        hb_margins = margins_by_hb.setdefault(hb, {})
        prev = hb_margins.get(sid)
        hb_margins[sid] = margin_pct if prev is None else max(prev, margin_pct)
        exc_by_hb[hb] = exc_by_hb.get(hb, 0) + int(b.get("exceedanceCount", 0))


def _build_headroom_30d(
    series_payloads: Sequence[Mapping[str, Any]], as_of_utc: int, window_days: int,
) -> list[dict[str, Any]]:
    cutoff_hb = ((as_of_utc - window_days * 86400) // _HEADROOM_BUCKET_SECONDS) * _HEADROOM_BUCKET_SECONDS
    margins_by_hb: dict[int, dict[str, float]] = {}
    exc_by_hb: dict[int, int] = {}
    for series in series_payloads:
        _accumulate_series_headroom(series, cutoff_hb, margins_by_hb, exc_by_hb)
    out: list[dict[str, Any]] = []
    for hb in sorted(margins_by_hb)[-MAX_HEADROOM_ENVELOPE_POINTS:]:
        vals = list(margins_by_hb[hb].values())
        out.append({
            "bucketStartUtc": hb,
            "minMarginPct": round(min(vals), 3),
            "medianMarginPct": round(float(statistics.median(vals)), 3),
            "maxMarginPct": round(max(vals), 3),
            "exceedanceCount": exc_by_hb.get(hb, 0),
            "seriesCount": len(vals),
        })
    return out


def _assemble_snapshot(
    now_dt: datetime, as_of_utc: int, horizon: int, quantile: float, days: int,
    entries: Sequence[ActiveForecasterEntry], active: ActiveForecasterEntry | None,
    series_payloads: Sequence[dict[str, Any]], *, section_id: str,
) -> dict[str, Any]:
    slug = format_horizon_slug(horizon)
    title = ACTIVE_MODEL_TITLE if section_id == ACTIVE_MODEL_SECTION_ID else f"{ACTIVE_MODEL_TITLE} ({slug})"
    payload: dict[str, Any] = {
        "schemaVersion": ACTIVE_MODEL_SCHEMA_VERSION, "timezone": CANONICAL_TIMEZONE,
        "horizonSeconds": horizon, "horizonSlug": slug, "targetQuantile": quantile,
        "windowDays": days, "asOfUtc": as_of_utc, "objective": _serialize_objective(quantile),
        "activeForecaster": None if active is None else _serialize_entry(active),
        "timeline": [_serialize_entry(e) for e in entries],
        "blendedWindows": _build_blended_windows(series_payloads),
        "headroom30d": _build_headroom_30d(series_payloads, as_of_utc, days),
        "series": list(series_payloads),
    }
    return {
        "schemaVersion": ACTIVE_MODEL_SCHEMA_VERSION, "sectionId": section_id,
        "category": ACTIVE_MODEL_CATEGORY, "title": title,
        "generatedAt": format_iso_utc(now_dt), "status": "pending" if active is None else "ok",
        "freshnessMaxAgeSeconds": ACTIVE_MODEL_FRESHNESS_SECONDS,
        "summary": _build_summary_text(active, series_payloads), "payload": payload,
        "history": [] if active is None else [_build_history_point(now_dt, as_of_utc, active, series_payloads, section_id)],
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
    section_id: str = ACTIVE_MODEL_SECTION_ID,
) -> dict[str, Any]:
    target_tuple = tuple(targets)
    if not target_tuple or not all(isinstance(t, CanonicalSeriesTarget) for t in target_tuple):
        raise ValueError("targets must be a non-empty sequence of CanonicalSeriesTarget")
    horizon, quantile = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False), require_quantile(target_quantile)
    days, now_dt = require_pos_int(window_days, "window_days"), require_utc(clock.now_utc(), "clock.now_utc()")
    as_of_utc = align_5m_floor(to_epoch_utc(now_dt))
    contexts = context_loader.load_contexts_batch([t.series for t in target_tuple], as_of_utc, HistorySpec(days * 86400))
    series_payloads = [
        _build_series_payload(t, forecast_log, contexts[context_loader.resolve_series(t.series)], as_of_utc, days, horizon, quantile)
        for t in target_tuple
    ]
    return _assemble_snapshot(
        now_dt, as_of_utc, horizon, quantile, days, schedule_store.list_entries(horizon_seconds=horizon),
        schedule_store.active_at(as_of_utc, horizon_seconds=horizon), series_payloads, section_id=section_id,
    )
