"""Status-page `pipeline_health` SectionSnapshot JSON builder.

User docs:
    Call `build_pipeline_health_snapshot(analytics, clock, live_enabled_sources=...)`
    to emit a schema-v1 `SectionSnapshot`-compatible JSON dictionary covering
    per-source freshness & lag, 5-minute completeness (`24h`/`7d`/`30d`),
    30-day daily completeness trends, reconciliation parity, privacy-sanitized
    recent ingest runs, and redacted GCS backup status.

Maintainer docs:
    Depends only on stdlib, `forecast_common`, and `forecast_data` modules —
    never imports `status_page` (preserving `quality/contract/layers.json`).
    Redacts GCS bucket URIs (exposing only a 12-char SHA-256 prefix) and strips
    raw `ingest_runs.detail` exception messages so public `status-data` commits
    stay secret- and stack-trace-free.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Final

from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.validation import require_pos_int
from forecast_data.analytics import (
    AnalyticsService,
    DailyCompletenessRow,
    SeriesQuery,
    SourceFreshness,
    StatsRow,
)
from forecast_data.models import (
    INTERVAL_SECONDS,
    BackupRecord,
    IngestRun,
    ReconciliationAudit,
    SourceSpec,
    align_5m_floor,
    to_epoch_utc,
)

PIPELINE_HEALTH_SCHEMA_VERSION: Final[int] = 1
PIPELINE_HEALTH_SECTION_ID: Final[str] = "pipeline_health"
PIPELINE_HEALTH_CATEGORY: Final[str] = "pipeline"
PIPELINE_HEALTH_TITLE: Final[str] = "Data Pipeline Health"
PIPELINE_HEALTH_FRESHNESS_SECONDS: Final[int] = 36 * 3600

LIVE_WARN_AFTER_SECONDS: Final[int] = 3600
LIVE_STALE_AFTER_SECONDS: Final[int] = 6 * 3600
RECONCILED_WARN_AFTER_SECONDS: Final[int] = 36 * 3600
RECONCILED_STALE_AFTER_SECONDS: Final[int] = 72 * 3600
BACKUP_WARN_AFTER_SECONDS: Final[int] = 30 * 3600
BACKUP_STALE_AFTER_SECONDS: Final[int] = 48 * 3600

COMPLETENESS_WINDOWS: Final[tuple[str, ...]] = ("24h", "7d", "30d")
RECENT_AUDITS_LIMIT: Final[int] = 20
RECENT_RUNS_LIMIT: Final[int] = 25
RECENT_BACKUPS_LIMIT: Final[int] = 10
SHA256_PREFIX_LEN: Final[int] = 12


def evaluate_lag_status(lag_seconds: int | None, warn_after: int, stale_after: int) -> str:
    """Classify lag seconds into `pending`, `ok`, `warn`, or `stale`."""
    if lag_seconds is None:
        return "pending"
    if lag_seconds > stale_after:
        return "stale"
    if lag_seconds > warn_after:
        return "warn"
    return "ok"


def _round_opt(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _serialize_completeness_row(row: StatsRow) -> dict[str, Any]:
    return {
        "expectedSlots": row.expected_slots,
        "validSlots": row.valid_slots,
        "completenessPct": round(row.completeness_pct, 2),
        "activeEntities": round(row.active_entities, 2),
        "meanKw": _round_opt(row.mean_kw, 2),
        "maxKw": _round_opt(row.max_kw, 2),
    }


def _empty_completeness_window(span_seconds: int) -> dict[str, Any]:
    return {
        "expectedSlots": max(1, span_seconds // INTERVAL_SECONDS),
        "validSlots": 0,
        "completenessPct": 0.0,
        "activeEntities": 0.0,
        "meanKw": None,
        "maxKw": None,
    }


def _query_source_completeness(
    analytics: AnalyticsService, source_id: str, anchor_utc: int
) -> dict[str, dict[str, Any]]:
    spans = {"24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
    if anchor_utc < INTERVAL_SECONDS:
        return {w: _empty_completeness_window(spans[w]) for w in COMPLETENESS_WINDOWS}
    query = SeriesQuery(source=source_id, start_utc=max(0, anchor_utc - 86400), end_utc=anchor_utc)
    resp = analytics.get_stats(query, anchor_utc=anchor_utc, windows=",".join(COMPLETENESS_WINDOWS))
    by_win = {row.window: _serialize_completeness_row(row) for row in resp.rows}
    return {w: by_win.get(w, _empty_completeness_window(spans[w])) for w in COMPLETENESS_WINDOWS}


def _serialize_source_health(
    spec: SourceSpec,
    fresh: SourceFreshness | None,
    *,
    is_live: bool,
    completeness: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    warn_after = LIVE_WARN_AFTER_SECONDS if is_live else RECONCILED_WARN_AFTER_SECONDS
    stale_after = LIVE_STALE_AFTER_SECONDS if is_live else RECONCILED_STALE_AFTER_SECONDS
    lag = None if fresh is None else fresh.lag_seconds
    return {
        "sourceId": spec.source_id,
        "displayName": spec.display_name,
        "mode": "live" if is_live else "reconciled_only",
        "healthStatus": evaluate_lag_status(lag, warn_after, stale_after),
        "earliestUtc": None if fresh is None else fresh.earliest_utc,
        "latestUtc": None if fresh is None else fresh.latest_utc,
        "lagSeconds": lag,
        "warnAfterSeconds": warn_after,
        "staleAfterSeconds": stale_after,
        "observationCount": 0 if fresh is None else fresh.observation_count,
        "entityCount": 0 if fresh is None else fresh.entity_count,
        "completeness": completeness,
    }


def _serialize_daily_rows(rows: Sequence[DailyCompletenessRow]) -> list[dict[str, Any]]:
    return [
        {
            "date": datetime.fromtimestamp(r.day_utc, tz=timezone.utc).date().isoformat(),
            "expectedSlots": r.expected_slots,
            "validSlots": r.valid_slots,
            "completenessPct": round(r.completeness_pct, 2),
            "activeEntities": round(r.active_entities, 2),
        }
        for r in rows
    ]


def _build_daily_completeness(
    analytics: AnalyticsService, anchor_utc: int, history_days: int
) -> list[dict[str, Any]]:
    end_utc = anchor_utc
    if end_utc < INTERVAL_SECONDS:
        return [{"sourceId": s.source_id, "displayName": s.display_name, "days": []} for s in analytics.source_specs]
    start_utc = max(0, ((end_utc // 86400) - (history_days - 1)) * 86400)
    if start_utc >= end_utc:
        start_utc = max(0, end_utc - INTERVAL_SECONDS)
    out: list[dict[str, Any]] = []
    for spec in analytics.source_specs:
        rows = analytics.get_daily_completeness(spec.source_id, start_utc, end_utc)
        out.append({"sourceId": spec.source_id, "displayName": spec.display_name, "days": _serialize_daily_rows(rows)})
    return out


def _serialize_audit(audit: ReconciliationAudit) -> dict[str, Any]:
    return {
        "source": audit.source,
        "tradingDate": audit.trading_date.isoformat(),
        "reconciledUtc": audit.reconciled_utc,
        "matchedSlots": audit.matched_slots,
        "missingLiveSlots": audit.missing_live_slots,
        "meanAbsDiffKw": _round_opt(audit.mean_abs_diff_kw, 3),
        "maxAbsDiffKw": _round_opt(audit.max_abs_diff_kw, 3),
    }


def _summarize_reconciliation_source(source_id: str, rows: Sequence[ReconciliationAudit]) -> dict[str, Any]:
    latest = rows[0]
    means = [r.mean_abs_diff_kw for r in rows if r.mean_abs_diff_kw is not None]
    maxes = [r.max_abs_diff_kw for r in rows if r.max_abs_diff_kw is not None]
    return {
        "sourceId": source_id,
        "auditDays": len(rows),
        "latestTradingDate": latest.trading_date.isoformat(),
        "latestReconciledUtc": latest.reconciled_utc,
        "totalMatchedSlots": sum(r.matched_slots for r in rows),
        "totalMissingLiveSlots": sum(r.missing_live_slots for r in rows),
        "meanAbsDiffKw": round(sum(means) / len(means), 3) if means else None,
        "maxAbsDiffKw": round(max(maxes), 3) if maxes else None,
    }


def _build_reconciliation_payload(audits: Sequence[ReconciliationAudit], now_utc: int) -> dict[str, Any]:
    cutoff = now_utc - 30 * 86400
    by_source: dict[str, list[ReconciliationAudit]] = {}
    for row in audits:
        if row.reconciled_utc >= cutoff:
            by_source.setdefault(row.source, []).append(row)
    summaries = [_summarize_reconciliation_source(sid, by_source[sid]) for sid in sorted(by_source)]
    return {
        "sources": summaries,
        "recentAudits": [_serialize_audit(a) for a in audits[:RECENT_AUDITS_LIMIT]],
    }


def _summarize_runs(runs: Sequence[IngestRun], cutoff_utc: int) -> dict[str, int]:
    scoped = [r for r in runs if r.started_utc >= cutoff_utc]
    ok_n = sum(1 for r in scoped if r.status == "ok")
    running_n = sum(1 for r in scoped if r.status == "running")
    return {"total": len(scoped), "ok": ok_n, "error": len(scoped) - ok_n - running_n, "running": running_n}


def _serialize_ingest_run(run: IngestRun) -> dict[str, Any]:
    duration = None if run.finished_utc is None else max(0, run.finished_utc - run.started_utc)
    # Intentionally omit `run.detail` so raw exception stacks/URLs never leak onto public `status-data`.
    return {
        "runId": run.run_id,
        "command": run.command,
        "source": run.source,
        "startedUtc": run.started_utc,
        "finishedUtc": run.finished_utc,
        "durationSeconds": duration,
        "status": run.status,
        "rowsWritten": run.rows_written,
    }


def _build_ingest_runs_payload(runs: Sequence[IngestRun], now_utc: int) -> dict[str, Any]:
    return {
        "summary24h": _summarize_runs(runs, now_utc - 86400),
        "summary7d": _summarize_runs(runs, now_utc - 7 * 86400),
        "recent": [_serialize_ingest_run(r) for r in runs[:RECENT_RUNS_LIMIT]],
    }


def _serialize_backup(record: BackupRecord, now_utc: int) -> dict[str, Any]:
    # Intentionally omit `record.bucket_uri` so private bucket names/paths never appear publicly.
    return {
        "snapshotId": record.snapshot_id,
        "createdUtc": record.created_utc,
        "ageSeconds": max(0, now_utc - record.created_utc),
        "fileCount": record.file_count,
        "totalBytes": record.total_bytes,
        "manifestSha256Prefix": record.manifest_sha256[:SHA256_PREFIX_LEN],
    }


def _build_backups_payload(backups: Sequence[BackupRecord], now_utc: int) -> dict[str, Any]:
    serialized = [_serialize_backup(b, now_utc) for b in backups[:RECENT_BACKUPS_LIMIT]]
    latest = serialized[0] if serialized else None
    age = None if latest is None else int(latest["ageSeconds"])
    return {
        "healthStatus": evaluate_lag_status(age, BACKUP_WARN_AFTER_SECONDS, BACKUP_STALE_AFTER_SECONDS),
        "warnAfterSeconds": BACKUP_WARN_AFTER_SECONDS,
        "staleAfterSeconds": BACKUP_STALE_AFTER_SECONDS,
        "totalCount": len(backups),
        "latest": latest,
        "recent": serialized,
    }


def _derive_overall_status(sources: Sequence[dict[str, Any]], backups: dict[str, Any]) -> str:
    has_obs = any(int(s["observationCount"]) > 0 for s in sources)
    if not has_obs and backups["latest"] is None:
        return "pending"
    if any(s["healthStatus"] == "stale" for s in sources) or backups["healthStatus"] == "stale":
        return "stale"
    return "ok"


def _format_age_hours(seconds: int | None) -> str:
    return "none" if seconds is None else f"{seconds / 3600.0:.1f}h ago"


def _build_summary_text(
    status: str, sources: Sequence[dict[str, Any]], backups: dict[str, Any]
) -> str:
    if status == "pending":
        return "Awaiting initial pipeline observations and GCS backups."
    healthy = sum(1 for s in sources if s["healthStatus"] == "ok")
    stale_ids = [str(s["sourceId"]) for s in sources if s["healthStatus"] == "stale"]
    warn_ids = [str(s["sourceId"]) for s in sources if s["healthStatus"] == "warn"]
    if stale_ids:
        src_part = f"{len(stale_ids)}/{len(sources)} sources stale ({', '.join(stale_ids)})"
    elif warn_ids:
        src_part = f"{healthy}/{len(sources)} sources healthy ({', '.join(warn_ids)} lagging)"
    else:
        src_part = f"{healthy}/{len(sources)} sources healthy"
    latest = backups["latest"]
    age_text = _format_age_hours(None if latest is None else int(latest["ageSeconds"]))
    return f"{src_part} · Latest backup {age_text}"


def _build_history_point(
    now_dt: datetime, status: str, sources: Sequence[dict[str, Any]], backups: dict[str, Any]
) -> dict[str, Any]:
    cov_vals = [float(s["completeness"]["24h"]["completenessPct"]) for s in sources if int(s["observationCount"]) > 0]
    latest = backups["latest"]
    return {
        "pointId": f"{now_dt.date().isoformat()}-{PIPELINE_HEALTH_SECTION_ID}",
        "timestamp": format_iso_utc(now_dt),
        "metrics": {
            "status": status,
            "backupAgeSeconds": None if latest is None else int(latest["ageSeconds"]),
            "minCompleteness24hPct": round(min(cov_vals), 2) if cov_vals else None,
            "sources": {
                str(s["sourceId"]): {
                    "lagSeconds": s["lagSeconds"],
                    "completeness24hPct": s["completeness"]["24h"]["completenessPct"],
                    "completeness7dPct": s["completeness"]["7d"]["completenessPct"],
                    "completeness30dPct": s["completeness"]["30d"]["completenessPct"],
                    "healthStatus": s["healthStatus"],
                }
                for s in sources
            },
        },
    }


def _sla_config_dict() -> dict[str, int]:
    return {
        "liveWarnSeconds": LIVE_WARN_AFTER_SECONDS,
        "liveStaleSeconds": LIVE_STALE_AFTER_SECONDS,
        "reconciledWarnSeconds": RECONCILED_WARN_AFTER_SECONDS,
        "reconciledStaleSeconds": RECONCILED_STALE_AFTER_SECONDS,
        "backupWarnSeconds": BACKUP_WARN_AFTER_SECONDS,
        "backupStaleSeconds": BACKUP_STALE_AFTER_SECONDS,
    }


def _collect_sources_health(
    analytics: AnalyticsService,
    anchor_utc: int,
    live_enabled_sources: frozenset[str] | None,
) -> list[dict[str, Any]]:
    health = analytics.get_health()
    return [
        _serialize_source_health(
            spec,
            health.sources.get(spec.source_id),
            is_live=(spec.supports_live if live_enabled_sources is None else spec.source_id in live_enabled_sources),
            completeness=_query_source_completeness(analytics, spec.source_id, anchor_utc),
        )
        for spec in analytics.source_specs
    ]


def _assemble_snapshot(
    now_dt: datetime, now_utc: int, sources: Sequence[dict[str, Any]], daily: list[dict[str, Any]],
    reconciliation: dict[str, Any], ingest_runs: dict[str, Any], backups: dict[str, Any],
) -> dict[str, Any]:
    status = _derive_overall_status(sources, backups)
    payload: dict[str, Any] = {
        "schemaVersion": PIPELINE_HEALTH_SCHEMA_VERSION, "nowUtc": now_utc, "slas": _sla_config_dict(),
        "sources": list(sources), "dailyCompleteness30d": daily,
        "reconciliation": reconciliation, "ingestRuns": ingest_runs, "backups": backups,
    }
    return {
        "schemaVersion": PIPELINE_HEALTH_SCHEMA_VERSION, "sectionId": PIPELINE_HEALTH_SECTION_ID,
        "category": PIPELINE_HEALTH_CATEGORY, "title": PIPELINE_HEALTH_TITLE,
        "generatedAt": format_iso_utc(now_dt), "status": status,
        "freshnessMaxAgeSeconds": PIPELINE_HEALTH_FRESHNESS_SECONDS,
        "summary": _build_summary_text(status, sources, backups), "payload": payload,
        "history": [] if status == "pending" else [_build_history_point(now_dt, status, sources, backups)],
    }


def build_pipeline_health_snapshot(
    analytics: AnalyticsService,
    clock: Clock | None = None,
    *,
    live_enabled_sources: frozenset[str] | None = None,
    history_days: int = 30,
) -> dict[str, Any]:
    """Build a schema-v1 `SectionSnapshot`-compatible dict for `pipeline_health`."""
    days = require_pos_int(history_days, "history_days")
    active_clock = analytics.clock if clock is None else clock
    now_dt = require_utc(active_clock.now_utc(), "clock.now_utc()")
    now_utc = to_epoch_utc(now_dt)
    anchor_utc = align_5m_floor(now_utc)
    sources = _collect_sources_health(analytics, anchor_utc, live_enabled_sources)
    reconciliation = _build_reconciliation_payload(analytics.store.read_reconciliation_audits(limit=200), now_utc)
    ingest_runs = _build_ingest_runs_payload(analytics.store.read_ingest_runs(limit=500), now_utc)
    backups = _build_backups_payload(analytics.store.read_backups(limit=100), now_utc)
    daily = _build_daily_completeness(analytics, anchor_utc, days)
    return _assemble_snapshot(now_dt, now_utc, sources, daily, reconciliation, ingest_runs, backups)
