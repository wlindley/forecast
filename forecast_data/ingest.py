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
from dataclasses import dataclass
from datetime import date, timedelta

import requests

from forecast_data.boundaries.clock import Clock
from forecast_data.models import Entity, Source, to_epoch_utc
from forecast_data.sources.heatpump import HeatpumpClient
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
