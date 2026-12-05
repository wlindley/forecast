"""Local read-only HTTP API and static asset server for electrical load exploration.

User docs:
    Call `create_server(analytics, host="127.0.0.1", port=8080)` (or run
    `python3 -m forecast_data.cli serve`) to serve the interactive Plotly.js
    explorer at `/` and JSON endpoints under `/api/{health,entities,series,stats,profile}`.

Maintainer docs:
    Depends only on `forecast_data.analytics`, `forecast_data.models`, and the
    Python stdlib (`http.server.ThreadingHTTPServer`). Binds `127.0.0.1` by
    default, enforces path-containment on `/static/*`, sets `nosniff` and
    `no-store` headers on API responses, and maps `ValueError` to HTTP 400.
"""
from __future__ import annotations

import json
import mimetypes
import pathlib
from dataclasses import asdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from forecast_data.analytics import AnalyticsService, SeriesQuery, StatsResponse
from forecast_data.models import INTERVAL_SECONDS, Source, align_5m_ceil, align_5m_floor, to_epoch_utc

DEFAULT_STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
RANGE_PRESETS: dict[str, int] = {
    "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400, "90d": 90 * 86400, "1y": 365 * 86400,
}


def _first(params: dict[str, list[str]], name: str, default: str | None = None) -> str | None:
    vals = params.get(name)
    return vals[0].strip() if (vals and vals[0].strip()) else default


def _parse_keys(params: dict[str, list[str]]) -> tuple[str, ...]:
    items: list[str] = []
    for raw in params.get("key", []) + params.get("keys", []):
        for part in raw.split(","):
            part = part.strip()
            if part:
                items.append(part)
    return tuple(dict.fromkeys(items))


def _parse_utc_ts(raw: str, *, ceil_align: bool = False) -> int:
    if raw.lstrip("+-").isdigit():
        epoch = int(raw)
        if epoch < 0:
            raise ValueError(f"Timestamp must be non-negative: {raw!r}")
    else:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid UTC timestamp: {raw!r}") from exc
        epoch = to_epoch_utc(dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt)
    return align_5m_ceil(epoch) if ceil_align else align_5m_floor(epoch)


def _resolve_window(
    params: dict[str, list[str]], source: Source, analytics: AnalyticsService
) -> tuple[int, int]:
    start_raw, end_raw = _first(params, "start"), _first(params, "end")
    preset = _first(params, "range", "7d") or "7d"
    if preset != "all" and preset not in RANGE_PRESETS:
        raise ValueError(f"Unsupported range preset: {preset!r}")
    health = analytics.get_health()
    fresh = health.sources[source.value]
    default_end = (fresh.latest_utc + INTERVAL_SECONDS) if fresh.latest_utc is not None else align_5m_floor(health.now_utc)
    end_utc = _parse_utc_ts(end_raw, ceil_align=True) if end_raw is not None else max(INTERVAL_SECONDS, default_end)
    if start_raw is not None:
        start_utc = _parse_utc_ts(start_raw, ceil_align=False)
    elif preset == "all" and fresh.earliest_utc is not None:
        start_utc = fresh.earliest_utc
    else:
        span = RANGE_PRESETS.get(preset, RANGE_PRESETS["7d"])
        start_utc = max(0, end_utc - span)
    return start_utc, end_utc


def _parse_series_query(params: dict[str, list[str]], analytics: AnalyticsService) -> SeriesQuery:
    src_raw = _first(params, "source", Source.NZ_EMI.value) or Source.NZ_EMI.value
    try:
        source = Source(src_raw)
    except ValueError as exc:
        raise ValueError(f"Unsupported source: {src_raw!r}") from exc
    start_utc, end_utc = _resolve_window(params, source, analytics)
    cohort_raw = _first(params, "cohort_before")
    cohort_before = _parse_utc_ts(cohort_raw) if cohort_raw is not None else None
    return SeriesQuery(
        source=source, start_utc=start_utc, end_utc=end_utc,
        level=_first(params, "level", "nz_total") or "nz_total",
        mode=_first(params, "mode", "fleet_total") or "fleet_total",
        keys=_parse_keys(params),
        resolution=_first(params, "resolution", "auto") or "auto",
        covariate=_first(params, "covariate"),
        cohort_before_utc=cohort_before,
    )


def _stats_to_dict(resp: StatsResponse) -> dict[str, object]:
    rows = []
    for row in resp.rows:
        item = asdict(row)
        item["completeness_pct"] = row.completeness_pct
        item["peak_to_p50"] = row.peak_to_p50
        rows.append(item)
    return {"source": resp.source, "series_key": resp.series_key, "anchor_utc": resp.anchor_utc, "rows": rows}


def _dispatch_api(path: str, params: dict[str, list[str]], analytics: AnalyticsService) -> dict[str, object] | None:
    if path == "/api/health":
        return asdict(analytics.get_health())
    if path == "/api/entities":
        src_raw = _first(params, "source", Source.NZ_EMI.value) or Source.NZ_EMI.value
        try:
            source = Source(src_raw)
        except ValueError as exc:
            raise ValueError(f"Unsupported source: {src_raw!r}") from exc
        return asdict(analytics.list_entities(source))
    if path == "/api/series":
        return asdict(analytics.get_series(_parse_series_query(params, analytics)))
    if path == "/api/stats":
        query = _parse_series_query(params, analytics)
        anchor_raw = _first(params, "anchor")
        anchor = _parse_utc_ts(anchor_raw, ceil_align=True) if anchor_raw is not None else None
        return _stats_to_dict(analytics.get_stats(query, anchor_utc=anchor))
    if path == "/api/profile":
        query = _parse_series_query(params, analytics)
        bins_raw = _first(params, "bins", "30") or "30"
        try:
            bins = int(bins_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid bins integer: {bins_raw!r}") from exc
        return asdict(analytics.get_profile(query, bins=bins))
    return None

