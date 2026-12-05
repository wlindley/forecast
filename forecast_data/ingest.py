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
    Entity, Quality, Source, align_5m_ceil, align_5m_floor, to_epoch_utc,
)
from forecast_data.sources.heatpump import (
    REQUESTED_FEEDS, HeatpumpBatch, HeatpumpClient, HeatpumpSystemFeeds, chunk_utc_range,
)
from forecast_data.sources.nz_emi_hist import NzEmiHistoricalClient
from forecast_data.sources.nz_emi_live import NzEmiLiveClient
from forecast_data.state import StateDb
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

    def backfill_nz(
        self,
        start_date: date,
        end_date: date,
        *,
        refresh_nsp: bool = True,
        compact: bool = True,
        fail_fast: bool = False,
    ) -> IngestSummary:
        """Idempotently backfill NZ EMI historical RTD trading days `[start_date, end_date]`."""
        if self._nz_hist is None:
            raise ValueError("nz_hist client is required for NZ backfill")
        days = _iter_dates(start_date, end_date)
        run_id = self._state.start_ingest_run("backfill", Source.NZ_EMI.value, self._now_epoch())
        if refresh_nsp:
            self._refresh_nz_nsp()
        done = self._state.list_completed_keys(Source.NZ_EMI, "backfill_day")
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

    def backfill_heatpump(
        self,
        start_utc: int,
        end_utc: int,
        *,
        system_ids: Sequence[str] | None = None,
        workers: int = 2,
        compact: bool = True,
        fail_fast: bool = False,
    ) -> IngestSummary:
        """Idempotently backfill HeatpumpMonitor systems in 30-day aligned chunks."""
        if self._heatpump is None:
            raise ValueError("heatpump client is required for HeatpumpMonitor backfill")
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers!r}")
        start, end = align_5m_floor(start_utc), align_5m_ceil(end_utc)
        run_id = self._state.start_ingest_run("backfill", Source.HEATPUMP.value, self._now_epoch())
        catalog = self._heatpump.fetch_catalog()
        self._state.upsert_entities(catalog)
        wanted = set(system_ids) if system_ids is not None else None
        entities = [e for e in catalog if wanted is None or e.entity_id in wanted]
        done = self._state.list_completed_keys(Source.HEATPUMP, "backfill_chunk")
        tasks, skipped, failed = self._plan_heatpump_tasks(entities, start, end, workers, done)
        ok = rows = 0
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
        if compact and ok > 0:
            self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
        return self._finish_summary(run_id, Source.HEATPUMP.value, "backfill", ok, skipped, failed, rows)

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

    def poll_heatpump(
        self,
        *,
        lookback_minutes: int = 30,
        active_within_days: int = 14,
        workers: int = 2,
        system_ids: Sequence[str] | None = None,
    ) -> IngestSummary:
        """Poll recent 5-minute windows for active HeatpumpMonitor systems."""
        if self._heatpump is None:
            raise ValueError("heatpump client is required for HeatpumpMonitor poll")
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers!r}")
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
                rows += self._state.upsert_observations(batch.observations)
                self._state.upsert_heatpump_covariates(batch.covariates)
                seen = [o.timestamp_utc for o in batch.observations if not o.is_missing]
                if seen:
                    ent = by_id[sid]
                    self._state.upsert_entities([
                        Entity(ent.source, sid, ent.name, ent.metadata, ent.first_seen_utc, max(seen))
                    ])
                ok += 1
        return self._finish_summary(run_id, Source.HEATPUMP.value, "poll", ok, 0, failed, rows)
