"""Resumable historical backfill, live polling, and daily reconciliation service.

User docs:
    Construct `IngestService(state, store, clock, nz_hist=..., nz_live=...,
    heatpump=...)` and call `backfill_nz`, `backfill_heatpump`, `poll_nz_live`,
    `poll_heatpump`, or `reconcile`. All backfill units are checkpointed in
    `state.sqlite` so interrupted runs resume cleanly without re-downloading.

Maintainer docs:
    Depends on `forecast_data.sources.*`, `forecast_data.storage.duckdb_store`,
    `forecast_data.state`, `forecast_data.boundaries.clock`, `models`, and
    `requests.RequestException`. HeatpumpMonitor HTTP fetches run on a bounded
    `ThreadPoolExecutor` while SQLite writes stay serialized on the caller
    thread to avoid write contention.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta

import requests

from forecast_data.boundaries.clock import Clock
from forecast_data.models import (
    INTERVAL_SECONDS, Entity, Observation, Quality, Source, align_5m_ceil,
    align_5m_floor, to_epoch_utc,
)
from forecast_data.sources.heatpump import (
    REQUESTED_FEEDS, HeatpumpBatch, HeatpumpClient, HeatpumpSystemFeeds, chunk_utc_range,
)
from forecast_data.sources.nz_emi_common import NZ_TZ
from forecast_data.sources.nz_emi_hist import NzEmiHistoricalClient, nz_trading_day_grid_utc
from forecast_data.sources.nz_emi_live import NzEmiAuthError, NzEmiLiveClient
from forecast_data.state import ReconciliationAudit, StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore


@dataclass(frozen=True)
class IngestSummary:
    source: str
    command: str
    succeeded_items: int
    skipped_items: int
    failed_items: int
    rows_written: int


@dataclass(frozen=True)
class ReconcileSummary:
    reconciled_days: int
    skipped_days: int
    failed_days: int
    compacted_observations: int
    compacted_covariates: int


def _iter_dates(start_date: date, end_date: date) -> tuple[date, ...]:
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    span = (end_date - start_date).days + 1
    return tuple(start_date + timedelta(days=i) for i in range(span))


def _nz_entities_from_hierarchy(rows: Sequence[object]) -> list[Entity]:
    seen: dict[str, Entity] = {}
    for row in rows:
        if row.poc not in seen:
            seen[row.poc] = Entity(
                Source.NZ_EMI, row.poc, f"{row.poc} ({row.region})",
                metadata=(("island", row.island.value), ("network", row.network), ("region", row.region)),
            )
    return list(seen.values())


def _compute_parity_audit(
    trading_date: date,
    reconciled_utc: int,
    live_rows: Sequence[tuple[int, str, float | None, bool]],
    rec_obs: Sequence[Observation],
) -> ReconciliationAudit:
    """Compare live RTD observations against reconciled daily CSV observations."""
    live_map = {(ts, eid): load for ts, eid, load, missing in live_rows if not missing and load is not None}
    diffs: list[float] = []
    missing_live = 0
    for rec in rec_obs:
        if rec.is_missing or rec.load_kw is None:
            continue
        live_val = live_map.get((rec.timestamp_utc, rec.entity_id))
        if live_val is None:
            missing_live += 1
        else:
            diffs.append(abs(rec.load_kw - live_val))
    max_diff = max(diffs) if diffs else None
    mean_diff = (sum(diffs) / len(diffs)) if diffs else None
    return ReconciliationAudit(trading_date, reconciled_utc, len(diffs), missing_live, max_diff, mean_diff)


class IngestService:
    """Orchestrates backfill, live polling, and reconciliation across both sources."""

    def __init__(
        self,
        state: StateDb,
        store: DuckDbParquetStore,
        clock: Clock,
        *,
        nz_hist: NzEmiHistoricalClient | None = None,
        nz_live: NzEmiLiveClient | None = None,
        heatpump: HeatpumpClient | None = None,
    ) -> None:
        self._state = state
        self._store = store
        self._clock = clock
        self._nz_hist = nz_hist
        self._nz_live = nz_live
        self._heatpump = heatpump

    def _now_epoch(self) -> int:
        return to_epoch_utc(self._clock.now_utc())

    def _refresh_nz_nsp(self) -> None:
        if self._nz_hist is None:
            raise ValueError("nz_hist client is required")
        rows = self._nz_hist.fetch_nsp_table()
        self._state.replace_nz_hierarchy(rows)
        self._state.upsert_entities(_nz_entities_from_hierarchy(rows))

    def _finish_summary(
        self, run_id: int, source: str, command: str, ok: int, skipped: int, failed: int, rows: int
    ) -> IngestSummary:
        status = "ok" if failed == 0 else "partial_failure"
        detail = f"ok={ok} skipped={skipped} failed={failed}"
        self._state.finish_ingest_run(run_id, self._now_epoch(), status, rows, detail)
        return IngestSummary(source, command, ok, skipped, failed, rows)

    def _backfill_nz_day(self, day: date) -> int:
        assert self._nz_hist is not None
        batch = self._nz_hist.fetch_dispatch_day(day)
        written = self._state.upsert_observations(batch.observations)
        self._state.upsert_nz_covariates(batch.covariates)
        self._state.set_checkpoint(Source.NZ_EMI, "backfill_day", day.isoformat(), "done", self._now_epoch())
        return written

    def _run_nz_days(
        self, days: Sequence[date], done: frozenset[str], run_id: int, fail_fast: bool
    ) -> tuple[int, int, int, int]:
        ok = skipped = failed = rows = 0
        for day in days:
            if day.isoformat() in done:
                skipped += 1
                continue
            try:
                rows += self._backfill_nz_day(day)
                ok += 1
            except requests.RequestException as exc:
                self._state.set_checkpoint(Source.NZ_EMI, "backfill_day", day.isoformat(), "failed", self._now_epoch(), str(exc))
                failed += 1
                if fail_fast:
                    self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", rows, str(exc))
                    raise
        return ok, skipped, failed, rows

    def backfill_nz(
        self, start_date: date, end_date: date, *, refresh_nsp: bool = True, compact: bool = True, fail_fast: bool = False
    ) -> IngestSummary:
        """Idempotently backfill NZ EMI historical RTD trading days `[start_date, end_date]`."""
        if self._nz_hist is None:
            raise ValueError("nz_hist client is required for NZ backfill")
        days = _iter_dates(start_date, end_date)
        run_id = self._state.start_ingest_run("backfill", Source.NZ_EMI.value, self._now_epoch())
        if refresh_nsp:
            self._refresh_nz_nsp()
        done = self._state.list_completed_keys(Source.NZ_EMI, "backfill_day")
        ok, skipped, failed, rows = self._run_nz_days(days, done, run_id, fail_fast)
        if compact and ok > 0:
            self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
        return self._finish_summary(run_id, Source.NZ_EMI.value, "backfill", ok, skipped, failed, rows)

    def _safe_fetch_available(self, sid: str) -> tuple[str, HeatpumpSystemFeeds | None, Exception | None]:
        assert self._heatpump is not None
        try:
            return sid, self._heatpump.fetch_available_feeds(sid), None
        except requests.RequestException as exc:
            return sid, None, exc

    def _safe_fetch_hpm_chunk(
        self, task: tuple[str, tuple[str, ...], int, int, Quality]
    ) -> tuple[str, int, int, HeatpumpBatch | None, Exception | None]:
        assert self._heatpump is not None
        sid, feeds, c_start, c_end, quality = task
        try:
            batch = self._heatpump.fetch_timeseries(sid, c_start, c_end, feeds=feeds, quality=quality)
            return sid, c_start, c_end, batch, None
        except requests.RequestException as exc:
            return sid, c_start, c_end, None, exc

    def _plan_heatpump_tasks(
        self, entities: Sequence[Entity], start: int, end: int, workers: int, done: frozenset[str]
    ) -> tuple[list[tuple[str, tuple[str, ...], int, int, Quality]], int, int]:
        tasks: list[tuple[str, tuple[str, ...], int, int, Quality]] = []
        skipped = failed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            avail_results = list(pool.map(self._safe_fetch_available, [e.entity_id for e in entities]))
        by_id = {e.entity_id: e for e in entities}
        for sid, feeds, err in avail_results:
            if err is not None:
                failed += 1
                continue
            if feeds is None or feeds.target_feed is None:
                continue
            tf, ent = feeds.target_feed, by_id[sid]
            self._state.upsert_entities([
                Entity(ent.source, sid, ent.name, ent.metadata, tf.start_utc, tf.end_utc)
            ])
            eff_start, eff_end = max(start, align_5m_floor(tf.start_utc)), min(end, align_5m_ceil(tf.end_utc))
            if eff_start >= eff_end:
                continue
            for c_start, c_end in chunk_utc_range(eff_start, eff_end):
                if f"{sid}:{c_start}:{c_end}" in done:
                    skipped += 1
                else:
                    tasks.append((sid, feeds.requested_feeds, c_start, c_end, Quality.RECONCILED))
        return tasks, skipped, failed

    def _execute_hpm_backfill_tasks(
        self, tasks: list[tuple[str, tuple[str, ...], int, int, Quality]], workers: int, run_id: int, fail_fast: bool
    ) -> tuple[int, int, int]:
        ok = failed = rows = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for sid, c_start, c_end, batch, err in pool.map(self._safe_fetch_hpm_chunk, tasks):
                key = f"{sid}:{c_start}:{c_end}"
                if err is not None or batch is None:
                    self._state.set_checkpoint(Source.HEATPUMP, "backfill_chunk", key, "failed", self._now_epoch(), str(err))
                    failed += 1
                    if fail_fast and err is not None:
                        self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", rows, str(err))
                        raise err
                    continue
                rows += self._state.upsert_observations(batch.observations)
                self._state.upsert_heatpump_covariates(batch.covariates)
                self._state.set_checkpoint(Source.HEATPUMP, "backfill_chunk", key, "done", self._now_epoch())
                ok += 1
        return ok, failed, rows

    def backfill_heatpump(
        self, start_utc: int, end_utc: int, *, system_ids: Sequence[str] | None = None,
        workers: int = 2, compact: bool = True, fail_fast: bool = False,
    ) -> IngestSummary:
        """Idempotently backfill HeatpumpMonitor systems in 30-day aligned chunks."""
        if self._heatpump is None or workers < 1:
            raise ValueError("heatpump client is required and workers must be >= 1")
        start, end = align_5m_floor(start_utc), align_5m_ceil(end_utc)
        run_id = self._state.start_ingest_run("backfill", Source.HEATPUMP.value, self._now_epoch())
        catalog = self._heatpump.fetch_catalog()
        self._state.upsert_entities(catalog)
        wanted = set(system_ids) if system_ids is not None else None
        entities = [e for e in catalog if wanted is None or e.entity_id in wanted]
        done = self._state.list_completed_keys(Source.HEATPUMP, "backfill_chunk")
        tasks, skipped, plan_failed = self._plan_heatpump_tasks(entities, start, end, workers, done)
        ok, run_failed, rows = self._execute_hpm_backfill_tasks(tasks, workers, run_id, fail_fast)
        if compact and ok > 0:
            self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
        return self._finish_summary(run_id, Source.HEATPUMP.value, "backfill", ok, skipped, plan_failed + run_failed, rows)

    def _active_heatpump_entities(
        self, now: int, active_within_days: int, system_ids: Sequence[str] | None
    ) -> list[Entity]:
        assert self._heatpump is not None
        entities = self._state.list_entities(Source.HEATPUMP) or self._heatpump.fetch_catalog()
        self._state.upsert_entities(entities)
        cutoff = now - active_within_days * 86400
        wanted = set(system_ids) if system_ids is not None else None
        return [
            e for e in entities
            if (wanted is not None and e.entity_id in wanted)
            or (wanted is None and (e.last_seen_utc is None or e.last_seen_utc >= cutoff))
        ]

    def _persist_hpm_poll(self, batch: HeatpumpBatch, ent: Entity) -> int:
        written = self._state.upsert_observations(batch.observations)
        self._state.upsert_heatpump_covariates(batch.covariates)
        seen = [o.timestamp_utc for o in batch.observations if not o.is_missing]
        if seen:
            self._state.upsert_entities([
                Entity(ent.source, ent.entity_id, ent.name, ent.metadata, ent.first_seen_utc, max(seen))
            ])
        return written

    def poll_heatpump(
        self, *, lookback_minutes: int = 30, active_within_days: int = 14,
        workers: int = 2, system_ids: Sequence[str] | None = None,
    ) -> IngestSummary:
        """Poll recent 5-minute windows for active HeatpumpMonitor systems."""
        if self._heatpump is None or workers < 1:
            raise ValueError("heatpump client is required and workers must be >= 1")
        now = self._now_epoch()
        end_utc = align_5m_floor(now)
        start_utc = max(0, end_utc - lookback_minutes * 60)
        run_id = self._state.start_ingest_run("poll", Source.HEATPUMP.value, now)
        active = self._active_heatpump_entities(now, active_within_days, system_ids)
        by_id = {e.entity_id: e for e in active}
        tasks = [(e.entity_id, REQUESTED_FEEDS, start_utc, end_utc, Quality.LIVE) for e in active]
        ok = failed = rows = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for sid, _, _, batch, err in pool.map(self._safe_fetch_hpm_chunk, tasks):
                if err is not None or batch is None:
                    failed += 1
                    continue
                rows += self._persist_hpm_poll(batch, by_id[sid])
                ok += 1
        return self._finish_summary(run_id, Source.HEATPUMP.value, "poll", ok, 0, failed, rows)

    def poll_nz_live(self, *, overlap_minutes: int = 15, default_lookback_minutes: int = 60) -> IngestSummary:
        """Poll NZ EMI live 5m RTD endpoint with `overlap_minutes` cursor overlap."""
        if self._nz_live is None:
            raise NzEmiAuthError("NZ EMI live client not configured (set NZ_EMI_API_KEY)")
        now = self._now_epoch()
        now_aligned = align_5m_floor(now)
        cp = self._state.get_checkpoint(Source.NZ_EMI, "poll_cursor", "latest")
        if cp is not None and cp.detail.isdigit():
            start_utc = max(0, int(cp.detail) - overlap_minutes * 60)
        else:
            start_utc = max(0, now_aligned - default_lookback_minutes * 60)
        end_utc = now_aligned + INTERVAL_SECONDS
        run_id = self._state.start_ingest_run("poll", Source.NZ_EMI.value, now)
        batch = self._nz_live.fetch_window(start_utc, end_utc)
        rows = self._state.upsert_observations(batch.observations)
        self._state.upsert_nz_covariates(batch.covariates)
        if batch.observations:
            latest_ts = max(o.timestamp_utc for o in batch.observations)
            self._state.set_checkpoint(Source.NZ_EMI, "poll_cursor", "latest", "done", now, str(latest_ts))
            pocs = sorted({o.entity_id for o in batch.observations})
            self._state.upsert_entities([Entity(Source.NZ_EMI, poc, poc, last_seen_utc=latest_ts) for poc in pocs])
        return self._finish_summary(run_id, Source.NZ_EMI.value, "poll", 1, 0, 0, rows)

    def _fetch_existing_nz_live(self, start_utc: int, end_utc: int) -> list[tuple[int, str, float | None, bool]]:
        with self._store.open_query_connection() as con:
            rows = con.execute(
                "SELECT timestamp_utc, entity_id, load_kw, is_missing FROM v_observations "
                "WHERE source = 'nz_emi' AND quality = 'live' AND timestamp_utc >= ? AND timestamp_utc < ?",
                [start_utc, end_utc],
            ).fetchall()
        return [(int(r[0]), str(r[1]), r[2], bool(r[3])) for r in rows]

    def _reconcile_nz_day(self, day: date) -> str:
        assert self._nz_hist is not None
        key = day.isoformat()
        existing = self._state.get_checkpoint(Source.NZ_EMI, "reconcile_day", key)
        if existing is not None and existing.status == "done":
            return "skipped"
        try:
            batch = self._nz_hist.fetch_dispatch_day(day)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return "skipped"
            return "failed"
        except requests.RequestException:
            return "failed"
        grid = nz_trading_day_grid_utc(day)
        live_rows = self._fetch_existing_nz_live(grid[0], grid[-1] + INTERVAL_SECONDS)
        now = self._now_epoch()
        audit = _compute_parity_audit(day, now, live_rows, batch.observations)
        self._state.upsert_observations(batch.observations)
        self._state.upsert_nz_covariates(batch.covariates)
        self._state.record_reconciliation_audit(audit)
        self._state.set_checkpoint(Source.NZ_EMI, "reconcile_day", key, "done", now)
        self._state.set_checkpoint(Source.NZ_EMI, "backfill_day", key, "done", now)
        return "reconciled"

    def reconcile(
        self, *, nz_days_back: int = 3, buffer_hours: int = 48, refresh_catalogs: bool = True
    ) -> ReconcileSummary:
        """Refresh catalogs, reconcile recent NZ CSVs with parity audit, and compact to Parquet."""
        if nz_days_back < 0 or buffer_hours < 0:
            raise ValueError("nz_days_back and buffer_hours must be >= 0")
        if refresh_catalogs:
            if self._nz_hist is not None:
                self._refresh_nz_nsp()
            if self._heatpump is not None:
                self._state.upsert_entities(self._heatpump.fetch_catalog())
        today_nz = self._clock.now_utc().astimezone(NZ_TZ).date()
        reconciled = skipped = failed = 0
        if self._nz_hist is not None and nz_days_back > 0:
            for offset in range(nz_days_back, 0, -1):
                outcome = self._reconcile_nz_day(today_nz - timedelta(days=offset))
                if outcome == "reconciled":
                    reconciled += 1
                elif outcome == "skipped":
                    skipped += 1
                else:
                    failed += 1
        cutoff = align_5m_floor(self._now_epoch()) - buffer_hours * 3600
        comp = self._store.compact_from_sqlite(cutoff_utc=cutoff, prune_sqlite=True)
        return ReconcileSummary(reconciled, skipped, failed, comp.observations_compacted, comp.covariates_compacted)
