from __future__ import annotations

import json
import math
import threading
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc
from forecast_data.analytics import FLEET_MODE_LABELS, AnalyticsService
from forecast_data.granularity_query import query_source_granularity
from forecast_data.granularity_traces import MIN_PRIVATE_ACTIVE_ENTITIES, TRACE_STEP_SECONDS
from forecast_data.models import INTERVAL_SECONDS, SourceSpec, align_5m_floor, to_epoch_utc
from forecast_data.volatility_models import (
    LevelOverviewSummary,
    LevelSummaryResult,
    SeriesVolatilityRow,
)

GRANULARITY_SCHEMA_VERSION: Final[int] = 1
GRANULARITY_SECTION_ID: Final[str] = "data_granularity"
GRANULARITY_CATEGORY: Final[str] = "data"
GRANULARITY_TITLE: Final[str] = "Data Granularity"
GRANULARITY_FRESHNESS_SECONDS: Final[int] = 36 * 3600
PUBLIC_FLEET_LEVELS: Final[tuple[str, ...]] = ("fleet_total", "per_active_mean")
GRANULARITY_WINDOWS: Final[tuple[tuple[str, int], ...]] = (("7d", 7 * 86400), ("30d", 30 * 86400))
MAX_SNAPSHOT_BYTES: Final[int] = 3_800_000

_METRIC_MAP: Final[tuple[tuple[str, str, int], ...]] = (
    ("p50", "p50_kw", 1), ("lf", "load_factor", 3), ("neg", "neg_slot_pct", 1),
    ("comp", "completeness_pct", 1), ("gap", "max_gap_min", 0), ("flat", "flat_5m_pct", 1),
    ("cv", "cv_5m", 3), ("p95", "p95_to_p50", 2), ("p99", "p99_to_p50", 2),
    ("p999", "p999_to_p50", 2), ("peak", "peak_to_p50", 2), ("tail", "upper_tail_ratio", 2),
    ("s5", "step_5m_abs_p95_pct", 1), ("r1hUp", "ramp_1h_up_p99_pct", 1),
    ("r1h", "r_1h", 3), ("r24h", "r_24h", 3), ("r2", "diurnal_r2", 3),
    ("d24", "diff_24h_abs_p95_pct", 1),
)
_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: dict[tuple[object, ...], dict[str, Any]] = {}


def public_levels_for_source(spec: SourceSpec) -> tuple[str, ...]:
    levels = [h.name for h in spec.hierarchy_levels]
    if spec.supports_fleet_modes:
        levels.extend(PUBLIC_FLEET_LEVELS)
    if spec.allow_public_entity_ids:
        levels.append("entity")
    return tuple(levels)


def _level_label(spec: SourceSpec, level: str) -> str:
    if level in spec.hierarchy_level_map:
        return spec.hierarchy_level_map[level].label
    if level in FLEET_MODE_LABELS:
        return FLEET_MODE_LABELS[level]
    return spec.entity_level_label


def _round_val(val: float | None, digits: int) -> int | float | None:
    if val is None or not math.isfinite(val):
        return None
    if digits == 0 or (digits == 1 and abs(val) >= 1000.0):
        return int(round(val))
    return round(val, digits)


def _serialize_row(row: SeriesVolatilityRow, *, min_active: int) -> dict[str, Any] | None:
    if min_active > 0 and row.max_active_entities < min_active:
        return None
    item: dict[str, Any] = {
        "key": row.key, "label": row.label, "emb": row.is_embedded,
        "actMin": int(round(row.min_active_entities)), "actMax": int(round(row.max_active_entities)),
        "min": _round_val(row.min_kw, 1),
    }
    for out_key, attr, digits in _METRIC_MAP:
        item[out_key] = _round_val(getattr(row, attr), digits)
    return item


def _serialize_overview(ov: LevelOverviewSummary) -> dict[str, Any]:
    metrics: dict[str, list[int | float | None]] = {}
    for out_key, attr, digits in _METRIC_MAP:
        dist = ov.metrics.get(attr)
        if dist is not None:
            metrics[out_key] = [_round_val(dist.median, digits), _round_val(dist.p10, digits), _round_val(dist.p90, digits)]
    return {
        "total": ov.total_keys, "eligible": ov.eligible_keys, "incomplete": ov.incomplete_keys,
        "negP50": ov.neg_p50_keys, "embedded": ov.embedded_keys, "metrics": metrics,
    }


def _resolve_anchor_utc(analytics: AnalyticsService, now_utc: int) -> tuple[int, bool]:
    health = analytics.get_health()
    latests = [src.latest_utc for src in health.sources.values() if src.latest_utc is not None]
    if not latests:
        return max(TRACE_STEP_SECONDS, (now_utc // TRACE_STEP_SECONDS) * TRACE_STEP_SECONDS), False
    raw_end = min(latests) + INTERVAL_SECONDS
    aligned = (raw_end // TRACE_STEP_SECONDS) * TRACE_STEP_SECONDS
    return (aligned if aligned >= TRACE_STEP_SECONDS else align_5m_floor(raw_end)), True


def _serialize_level_window(res: LevelSummaryResult, *, min_active: int) -> dict[str, Any]:
    rows = [item for r in res.rows if (item := _serialize_row(r, min_active=min_active)) is not None]
    ov = _serialize_overview(res.overview) if rows else _serialize_overview(LevelOverviewSummary(0, 0, 0, 0, 0, {}))
    return {"overview": ov, "rows": rows}


def _build_source_block(
    analytics: AnalyticsService, spec: SourceSpec, anchor_utc: int, win_bounds: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    del anchor_utc
    levels = public_levels_for_source(spec)
    min_active = 0 if spec.allow_public_entity_ids else MIN_PRIVATE_ACTIVE_ENTITIES
    by_win, traces = query_source_granularity(analytics.store, spec, levels, win_bounds)
    lvl_items: list[dict[str, Any]] = []
    for lvl in levels:
        win_data = {w: _serialize_level_window(by_win[w][lvl], min_active=min_active) for w in ("7d", "30d") if lvl in by_win.get(w, {})}
        guarded = bool(spec.hygiene.guards_for_level(lvl))
        lvl_items.append({"level": lvl, "label": _level_label(spec, lvl), "guarded": guarded, "windows": win_data, "traces": traces.get(lvl, {})})
    return {
        "sourceId": spec.source_id, "displayName": spec.display_name, "timezone": spec.timezone,
        "attribution": spec.attribution, "allowPublicEntityIds": spec.allow_public_entity_ids,
        "defaultLevel": spec.default_level, "levels": lvl_items,
    }


def _encoded_size(snapshot: dict[str, Any]) -> int:
    return len(json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode("utf-8"))


def _entity_trace_priority(rows_30d: list[dict[str, Any]]) -> dict[str, tuple[int, int, float]]:
    out: dict[str, tuple[int, int, float]] = {}
    for r in rows_30d:
        p50 = r.get("p50")
        comp = r.get("comp")
        p50_val = float(p50) if isinstance(p50, (int, float)) else -1.0
        comp_val = float(comp) if isinstance(comp, (int, float)) else 0.0
        not_emb = 0 if r.get("emb") else 1
        eligible = 1 if (not_emb and comp_val >= 90.0 and p50_val > 0.0) else 0
        out[str(r["key"])] = (not_emb, eligible, p50_val)
    return out


def _enforce_size_budget(snapshot: dict[str, Any], *, max_bytes: int = MAX_SNAPSHOT_BYTES) -> None:
    current = _encoded_size(snapshot)
    if current <= max_bytes:
        return
    candidates: list[tuple[tuple[int, int, float], str, dict[str, Any], int]] = []
    for src in snapshot["payload"]["sources"]:
        for lvl in src["levels"]:
            if lvl["level"] != "entity":
                continue
            prio_map = _entity_trace_priority((lvl["windows"].get("30d") or {}).get("rows") or [])
            for key, trace in lvl["traces"].items():
                cost = len(json.dumps({key: trace}, allow_nan=False, separators=(",", ":")).encode("utf-8")) - 1
                candidates.append((prio_map.get(key, (0, 0, -1.0)), key, lvl["traces"], cost))
    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, key, traces, cost in candidates:
        if current <= max_bytes:
            break
        traces.pop(key, None)
        current -= cost
    while candidates and _encoded_size(snapshot) > max_bytes:
        _, key, traces, _ = candidates.pop(0)
        traces.pop(key, None)


def _window_fingerprints(analytics: AnalyticsService, start_utc: int, end_utc: int) -> tuple[object, ...]:
    fps: list[object] = []
    for spec in analytics.source_specs:
        max_pad = max((spec.hygiene.series_scan_padding_seconds(lvl) for lvl in public_levels_for_source(spec)), default=0)
        fps.append((spec.source_id, analytics.store.fingerprint_window(spec.source_id, max(0, start_utc - max_pad), end_utc)))
    return tuple(fps)


def _assemble_snapshot(
    sources: list[dict[str, Any]], now_iso: str, anchor_utc: int, win_bounds: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    t_start, t_end = win_bounds["30d"]
    total_levels = sum(len(s["levels"]) for s in sources)
    total_series = sum(len(((lv["windows"].get("30d") or {}).get("rows") or ())) for s in sources for lv in s["levels"])
    status = "ok" if total_series > 0 else "pending"
    summary = f"{len(sources)} sources · {total_series} series across {total_levels} granularities (7d/30d)" if total_series > 0 else "No observations ingested yet"
    return {
        "schemaVersion": GRANULARITY_SCHEMA_VERSION, "sectionId": GRANULARITY_SECTION_ID,
        "category": GRANULARITY_CATEGORY, "title": GRANULARITY_TITLE,
        "generatedAt": now_iso, "status": status,
        "freshnessMaxAgeSeconds": GRANULARITY_FRESHNESS_SECONDS, "summary": summary,
        "payload": {
            "schemaVersion": GRANULARITY_SCHEMA_VERSION, "anchorUtc": anchor_utc,
            "windows": {k: {"startUtc": s, "endUtc": e} for k, (s, e) in win_bounds.items()},
            "traceGrid": {"startUtc": t_start, "stepSeconds": TRACE_STEP_SECONDS, "count": max(1, (t_end - t_start) // TRACE_STEP_SECONDS)},
            "sources": sources,
        },
        "history": [],
    }


def build_granularity_snapshot(analytics: AnalyticsService, clock: Clock | None = None) -> dict[str, Any]:
    now_dt = (clock or analytics.clock).now_utc()
    anchor_utc, has_data = _resolve_anchor_utc(analytics, to_epoch_utc(now_dt))
    win_bounds = {name: (max(0, anchor_utc - span), anchor_utc) for name, span in GRANULARITY_WINDOWS}
    t_start, t_end = win_bounds["30d"]
    cache_key = (id(analytics), anchor_utc, _window_fingerprints(analytics, t_start, t_end))
    with _CACHE_LOCK:
        cached = _SNAPSHOT_CACHE.get(cache_key)
        if cached is not None:
            return cached
    sources = [_build_source_block(analytics, spec, anchor_utc, win_bounds) for spec in analytics.source_specs] if has_data else []
    snapshot = _assemble_snapshot(sources, format_iso_utc(now_dt), anchor_utc, win_bounds)
    _enforce_size_budget(snapshot)
    with _CACHE_LOCK:
        if len(_SNAPSHOT_CACHE) >= 4:
            _SNAPSHOT_CACHE.clear()
        _SNAPSHOT_CACHE[cache_key] = snapshot
    return snapshot
