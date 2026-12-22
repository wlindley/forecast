from __future__ import annotations

import json
import logging
import math
import mimetypes
import pathlib
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from forecast_common import validate_trace_filename
from forecast_data.analytics import EXTENDED_STATS_WINDOWS, AnalyticsService, SeriesQuery, StatsResponse
from forecast_data.granularity_snapshot import GRANULARITY_SECTION_ID, build_granularity_snapshot
from forecast_data.models import INTERVAL_SECONDS, align_5m_ceil, align_5m_floor, to_epoch_utc
from forecast_data.pipeline_health import (
    PIPELINE_HEALTH_SECTION_ID,
    PipelineHealthCache,
    build_pipeline_health_snapshot,
)
from forecast_data.volatility_models import LevelSummaryQuery

DEFAULT_STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
RANGE_PRESETS: dict[str, int] = dict(EXTENDED_STATS_WINDOWS)
SNAPSHOT_MAX_BYTES = 2 * 1024 * 1024
_SNAPSHOT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SNAPSHOT_PREFIX = "/api/snapshots/"
_TRACE_SNAPSHOT_PREFIX = "/api/snapshots/traces/"
_LOGGER = logging.getLogger(__name__)


def _sanitize_json(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json(v) for v in value]
    return value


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


def _resolve_source_id(params: dict[str, list[str]], analytics: AnalyticsService) -> str:
    default_src = analytics.source_specs[0].source_id
    src_raw = _first(params, "source", default_src) or default_src
    return analytics.get_spec(src_raw).source_id


def _resolve_window(
    params: dict[str, list[str]], source_id: str, analytics: AnalyticsService
) -> tuple[int, int]:
    start_raw, end_raw = _first(params, "start"), _first(params, "end")
    if start_raw is not None and end_raw is not None:
        return _parse_utc_ts(start_raw, ceil_align=False), _parse_utc_ts(end_raw, ceil_align=True)
    preset = _first(params, "range", "7d") or "7d"
    if preset != "all" and preset not in RANGE_PRESETS:
        raise ValueError(f"Unsupported range preset: {preset!r}")
    earliest_utc, latest_utc, now_utc = analytics.get_source_bounds(source_id)
    default_end = (latest_utc + INTERVAL_SECONDS) if latest_utc is not None else align_5m_floor(now_utc)
    end_utc = _parse_utc_ts(end_raw, ceil_align=True) if end_raw is not None else max(INTERVAL_SECONDS, default_end)
    if start_raw is not None:
        start_utc = _parse_utc_ts(start_raw, ceil_align=False)
    elif preset == "all" and earliest_utc is not None:
        start_utc = earliest_utc
    else:
        span = RANGE_PRESETS.get(preset, RANGE_PRESETS["7d"])
        start_utc = max(0, end_utc - span)
    return start_utc, end_utc


def _parse_series_query(params: dict[str, list[str]], analytics: AnalyticsService) -> SeriesQuery:
    source_id = _resolve_source_id(params, analytics)
    start_utc, end_utc = _resolve_window(params, source_id, analytics)
    cohort_raw = _first(params, "cohort_before")
    cohort_before = _parse_utc_ts(cohort_raw) if cohort_raw is not None else None
    return SeriesQuery(
        source=source_id, start_utc=start_utc, end_utc=end_utc,
        level=_first(params, "level") or _first(params, "mode"),
        keys=_parse_keys(params),
        resolution=_first(params, "resolution", "auto") or "auto",
        covariate=_first(params, "covariate"),
        cohort_before_utc=cohort_before,
    )


def _parse_level_summary_query(params: dict[str, list[str]], analytics: AnalyticsService) -> LevelSummaryQuery:
    source_id = _resolve_source_id(params, analytics)
    spec = analytics.get_spec(source_id)
    start_utc, end_utc = _resolve_window(params, source_id, analytics)
    cohort_raw = _first(params, "cohort_before")
    cohort_before = _parse_utc_ts(cohort_raw) if cohort_raw is not None else None
    raw_levels = [
        p.strip()
        for raw in params.get("level", []) + params.get("levels", [])
        for p in raw.split(",")
        if p.strip()
    ]
    if not raw_levels:
        raw_levels = [h.name for h in spec.hierarchy_levels] or [spec.default_level]
    return LevelSummaryQuery(source_id, tuple(raw_levels), start_utc, end_utc, cohort_before)


def _stats_to_dict(resp: StatsResponse) -> dict[str, object]:
    rows = []
    for row in resp.rows:
        item = asdict(row)
        item["completeness_pct"] = row.completeness_pct
        item["peak_to_p50"] = row.peak_to_p50
        rows.append(item)
    return {"source": resp.source, "series_key": resp.series_key, "anchor_utc": resp.anchor_utc, "rows": rows}


@dataclass(frozen=True, slots=True)
class _RawJsonBytes:

    data: bytes


class _ValidatedStampCache:

    _MAX_ENTRIES = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stamps: dict[pathlib.Path, tuple[int, int, int]] = {}

    def has(self, target: pathlib.Path, stamp: tuple[int, int, int]) -> bool:
        with self._lock:
            return self._stamps.get(target) == stamp

    def put(self, target: pathlib.Path, stamp: tuple[int, int, int]) -> None:
        with self._lock:
            if target not in self._stamps and len(self._stamps) >= self._MAX_ENTRIES:
                self._stamps.pop(next(iter(self._stamps)))
            self._stamps[target] = stamp


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {token!r}")


def _validate_json_object_bytes(raw: bytes, label: str) -> _RawJsonBytes:
    try:
        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"Corrupt snapshot JSON for {label!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Corrupt snapshot JSON for {label!r}: expected object")
    return _RawJsonBytes(raw)


def _read_bounded_json_bytes(
    snapshots_dir: pathlib.Path | None,
    rel_path: pathlib.Path,
    label: str,
    stamp_cache: _ValidatedStampCache | None = None,
) -> _RawJsonBytes | None:
    if snapshots_dir is None:
        return None
    target = (snapshots_dir / rel_path).resolve()
    if not target.is_relative_to(snapshots_dir) or not target.is_file():
        return None
    st = target.stat()
    with target.open("rb") as fh:
        raw = fh.read(SNAPSHOT_MAX_BYTES + 1)
    if len(raw) > SNAPSHOT_MAX_BYTES:
        raise RuntimeError(f"Snapshot {label!r} exceeds size limit of {SNAPSHOT_MAX_BYTES} bytes")
    stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
    if stamp_cache is not None and len(raw) == st.st_size and stamp_cache.has(target, stamp):
        return _RawJsonBytes(raw)
    validated = _validate_json_object_bytes(raw, label)
    if stamp_cache is not None and len(raw) == st.st_size:
        stamp_cache.put(target, stamp)
    return validated


def _load_snapshot_payload(
    snapshots_dir: pathlib.Path | None,
    raw_slug: str,
    stamp_cache: _ValidatedStampCache | None = None,
) -> _RawJsonBytes | None:
    slug = unquote(raw_slug)
    if not _SNAPSHOT_SLUG_RE.fullmatch(slug):
        raise ValueError(f"Invalid snapshot section slug: {slug!r}")
    return _read_bounded_json_bytes(snapshots_dir, pathlib.Path(slug) / "latest.json", slug, stamp_cache)


def _load_trace_payload(
    snapshots_dir: pathlib.Path | None,
    raw_name: str,
    stamp_cache: _ValidatedStampCache | None = None,
) -> _RawJsonBytes | None:
    fname = validate_trace_filename(unquote(raw_name))
    return _read_bounded_json_bytes(snapshots_dir, pathlib.Path("traces") / fname, fname, stamp_cache)


def _parse_bins(params: dict[str, list[str]]) -> int:
    bins_raw = _first(params, "bins", "30") or "30"
    try:
        return int(bins_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid bins integer: {bins_raw!r}") from exc


def _resolve_snapshot_api(
    raw_slug: str,
    analytics: AnalyticsService,
    snapshots_dir: pathlib.Path | None,
    live_enabled_sources: frozenset[str] | None,
    pipeline_health_cache: PipelineHealthCache | None = None,
    stamp_cache: _ValidatedStampCache | None = None,
) -> dict[str, object] | _RawJsonBytes | None:
    static_payload = _load_snapshot_payload(snapshots_dir, raw_slug, stamp_cache)
    if static_payload is not None:
        return static_payload
    slug = unquote(raw_slug)
    if slug == PIPELINE_HEALTH_SECTION_ID:
        if pipeline_health_cache is not None:
            return pipeline_health_cache.get_or_build(analytics, live_enabled_sources=live_enabled_sources)
        return build_pipeline_health_snapshot(analytics, live_enabled_sources=live_enabled_sources)
    if slug == GRANULARITY_SECTION_ID:
        return build_granularity_snapshot(analytics)
    return None


def _dispatch_health(params: dict[str, list[str]], analytics: AnalyticsService) -> dict[str, object]:
    mode = _first(params, "mode", "full") or "full"
    if mode == "liveness":
        return asdict(analytics.get_liveness())
    if mode == "ready":
        return asdict(analytics.get_readiness())
    if mode == "full":
        return asdict(analytics.get_health())
    raise ValueError(f"Unsupported health mode: {mode!r}")


def _dispatch_stats(params: dict[str, list[str]], analytics: AnalyticsService) -> dict[str, object]:
    query = _parse_series_query(params, analytics)
    anchor_raw = _first(params, "anchor")
    anchor = _parse_utc_ts(anchor_raw, ceil_align=True) if anchor_raw is not None else None
    return _stats_to_dict(analytics.get_stats(query, anchor_utc=anchor, windows=_first(params, "windows")))


def _dispatch_api(
    path: str, params: dict[str, list[str]], analytics: AnalyticsService,
    snapshots_dir: pathlib.Path | None = None, live_enabled_sources: frozenset[str] | None = None,
    pipeline_health_cache: PipelineHealthCache | None = None,
    stamp_cache: _ValidatedStampCache | None = None,
) -> dict[str, object] | _RawJsonBytes | None:
    if path.startswith(_TRACE_SNAPSHOT_PREFIX):
        return _load_trace_payload(snapshots_dir, path[len(_TRACE_SNAPSHOT_PREFIX):], stamp_cache)
    if path.startswith(_SNAPSHOT_PREFIX):
        return _resolve_snapshot_api(
            path[len(_SNAPSHOT_PREFIX):], analytics, snapshots_dir,
            live_enabled_sources, pipeline_health_cache, stamp_cache,
        )
    if path == "/api/sources":
        return {"sources": [asdict(s) for s in analytics.list_sources()]}
    if path == "/api/health":
        return _dispatch_health(params, analytics)
    if path == "/api/entities":
        return asdict(analytics.list_entities(_resolve_source_id(params, analytics)))
    if path == "/api/series":
        return asdict(analytics.get_series(_parse_series_query(params, analytics)))
    if path == "/api/stats":
        return _dispatch_stats(params, analytics)
    if path == "/api/profile":
        return asdict(analytics.get_profile(_parse_series_query(params, analytics), bins=_parse_bins(params)))
    if path == "/api/level-summary":
        q = _parse_level_summary_query(params, analytics)
        return {"source": q.source, "start_utc": q.start_utc, "end_utc": q.end_utc, "levels": [r.to_dict() for r in analytics.get_level_summaries(q)]}
    return None

class ForecastHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        analytics: AnalyticsService,
        static_dir: pathlib.Path,
        *,
        snapshots_dir: pathlib.Path | None = None,
        live_enabled_sources: frozenset[str] | None = None,
        quiet: bool = False,
    ) -> None:
        self.analytics = analytics
        self.static_dir = static_dir.resolve()
        self.snapshots_dir = snapshots_dir.resolve() if snapshots_dir is not None else None
        self.live_enabled_sources = live_enabled_sources
        self.pipeline_health_cache = PipelineHealthCache()
        self.snapshot_stamp_cache = _ValidatedStampCache()
        self.quiet = quiet
        super().__init__(server_address, ForecastRequestHandler)


class ForecastRequestHandler(BaseHTTPRequestHandler):
    server: ForecastHttpServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(self, status: int, body: bytes, content_type: str, *, cache_control: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(self, status: int, payload: object) -> None:
        raw = json.dumps(_sanitize_json(payload), allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8", cache_control="no-store")

    def _serve_static(self, rel_path: str) -> None:
        decoded = unquote(rel_path).lstrip("/")
        target = (self.server.static_dir / decoded).resolve()
        if not target.is_relative_to(self.server.static_dir) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        mime, _ = mimetypes.guess_type(target.name)
        ctype = f"{mime}; charset=utf-8" if mime and mime.startswith("text/") else (mime or "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype, cache_control="no-cache")

    def _serve_api(self, path: str, query: str) -> None:
        try:
            payload = _dispatch_api(
                path,
                parse_qs(query, keep_blank_values=False),
                self.server.analytics,
                self.server.snapshots_dir,
                self.server.live_enabled_sources,
                self.server.pipeline_health_cache,
                self.server.snapshot_stamp_cache,
            )
            if payload is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            if isinstance(payload, _RawJsonBytes):
                self._send_bytes(HTTPStatus.OK, payload.data, "application/json; charset=utf-8", cache_control="no-store")
                return
            code = HTTPStatus.SERVICE_UNAVAILABLE if (path == "/api/health" and payload.get("status") == "error") else HTTPStatus.OK
            self._send_json(code, payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            if not self.server.quiet:
                _LOGGER.exception("Unhandled error handling %s", self.path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        self._serve_api(path, parsed.query)


def create_server(
    analytics: AnalyticsService,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    static_dir: pathlib.Path | None = None,
    snapshots_dir: pathlib.Path | None = None,
    live_enabled_sources: frozenset[str] | None = None,
    quiet: bool = False,
) -> ForecastHttpServer:
    if not host or not host.strip():
        raise ValueError("host must be a non-empty string")
    if port < 0 or port > 65535:
        raise ValueError(f"port must be in 0..65535, got {port!r}")
    return ForecastHttpServer(
        (host, port),
        analytics,
        static_dir or DEFAULT_STATIC_DIR,
        snapshots_dir=snapshots_dir,
        live_enabled_sources=live_enabled_sources,
        quiet=quiet,
    )
