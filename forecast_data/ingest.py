"""Source-agnostic resumable backfill, live polling, and reconciliation service.

User docs:
    Construct `IngestService(state, store, clock, sources)` with a mapping of
    `source_id -> DataSource` adapters (e.g. from `create_default_sources`) and
    call `backfill`, `poll`, or `reconcile`. All backfill units are checkpointed
    in `state.sqlite` so interrupted runs resume cleanly without re-downloading.

Maintainer docs:
    Depends only on `forecast_data.sources.base`, `forecast_data.models`,
    `forecast_data.state`, `forecast_data.storage.duckdb_store`,
    `forecast_data.boundaries.clock`, and `requests.RequestException` — zero
    concrete source imports. Multi-worker backfill HTTP fetches run on a
    bounded in-flight sliding window (`workers * 2`) over `ThreadPoolExecutor`
    while SQLite writes and periodic Parquet compaction stay serialized on the
    caller thread so memory and SQLite buffer size remain bounded.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date

import requests

from forecast_data.boundaries.clock import Clock
from forecast_data.models import Observation, SourceBatch, align_5m_floor, to_epoch_utc
from forecast_data.sources.base import BackfillUnit, DataSource, PollContext, ReconcileUnit
from forecast_data.state import ReconciliationAudit, StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore

DEFAULT_COMPACT_EVERY_ROWS = 1_000_000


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


def _compute_parity_audit(
    source_id: str,
    trading_date: date,
    reconciled_utc: int,
    live_rows: Sequence[tuple[int, str, float | None, bool]],
    rec_obs: Sequence[Observation],
) -> ReconciliationAudit:
    """Compare existing live observations against reconciled historical observations."""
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
    return ReconciliationAudit(source_id, trading_date, reconciled_utc, len(diffs), missing_live, max_diff, mean_diff)


def _validate_backfill_args(workers: int, compact_every_rows: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    if isinstance(compact_every_rows, bool) or not isinstance(compact_every_rows, int) or compact_every_rows < 0:
        raise ValueError(f"compact_every_rows must be an int >= 0, got {compact_every_rows!r}")


def _safe_fetch_unit(source: DataSource, unit: BackfillUnit) -> tuple[BackfillUnit, SourceBatch | None, Exception | None]:
    try:
        return unit, source.fetch_backfill_unit(unit), None
    except requests.RequestException as exc:
        return unit, None, exc


class IngestService:
    """Orchestrates backfill, live polling, and reconciliation across any `DataSource`."""

    def __init__(
        self,
        state: StateDb,
        store: DuckDbParquetStore,
        clock: Clock,
        sources: Mapping[str, DataSource],
    ) -> None:
        self._state = state
        self._store = store
        self._clock = clock
        for sid, src in sources.items():
            if sid != src.spec.source_id:
                raise ValueError(f"Source key {sid!r} does not match spec.source_id {src.spec.source_id!r}")
        self._sources = dict(sources)

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(self._sources)

    def get_source(self, source_id: str) -> DataSource:
        if source_id not in self._sources:
            raise ValueError(f"Unsupported source: {source_id!r}")
        return self._sources[source_id]

    def _now_epoch(self) -> int:
        return to_epoch_utc(self._clock.now_utc())

    def _persist_batch(self, batch: SourceBatch) -> int:
        written = self._state.upsert_observations(batch.observations)
        self._state.upsert_covariates(batch.covariates)
        self._state.upsert_entities(batch.entities)
        return written

    def _finish_summary(
        self, run_id: int, source_id: str, command: str, ok: int, skipped: int, failed: int, rows: int
    ) -> IngestSummary:
        status = "ok" if failed == 0 else "partial_failure"
        detail = f"ok={ok} skipped={skipped} failed={failed}"
        self._state.finish_ingest_run(run_id, self._now_epoch(), status, rows, detail)
        return IngestSummary(source_id, command, ok, skipped, failed, rows)

    def refresh_catalog(self, source_id: str) -> int:
        """Fetch and persist a source's entities and optional hierarchy mapping."""
        src = self.get_source(source_id)
        catalog = src.fetch_catalog()
        count = self._state.upsert_entities(catalog.entities)
        if src.spec.hierarchy_levels or catalog.hierarchy:
            self._state.replace_entity_hierarchy(source_id, catalog.hierarchy)
        return count

    def _iter_unit_results(
        self, src: DataSource, units: Sequence[BackfillUnit], workers: int
    ) -> Iterable[tuple[BackfillUnit, SourceBatch | None, Exception | None]]:
        if workers <= 1 or len(units) <= 1:
            for unit in units:
                yield _safe_fetch_unit(src, unit)
            return
        # Bound in-flight futures so fast HTTP workers cannot pile completed batches in RAM.
        it = iter(units)
        pool = ThreadPoolExecutor(max_workers=workers)
        in_flight: set[Future[tuple[BackfillUnit, SourceBatch | None, Exception | None]]] = set()
        try:
            for _ in range(workers * 2):
                unit = next(it, None)
                if unit is None:
                    break
                in_flight.add(pool.submit(_safe_fetch_unit, src, unit))
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    yield fut.result()
                    unit = next(it, None)
                    if unit is not None:
                        in_flight.add(pool.submit(_safe_fetch_unit, src, unit))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _run_backfill_units(
        self, src: DataSource, scope: str, pending: Sequence[BackfillUnit],
        workers: int, run_id: int, fail_fast: bool, *, compact: bool, compact_every_rows: int,
    ) -> tuple[int, int, int]:
        ok = failed = rows = buffered = 0
        sid = src.spec.source_id
        for unit, batch, err in self._iter_unit_results(src, pending, workers):
            if err is not None or batch is None:
                self._state.set_checkpoint(sid, scope, unit.cursor_key, "failed", self._now_epoch(), str(err))
                failed += 1
                if fail_fast and err is not None:
                    self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", rows, str(err))
                    raise err
                continue
            rows += self._persist_batch(batch)
            self._state.set_checkpoint(sid, scope, unit.cursor_key, "done", self._now_epoch())
            ok += 1
            buffered += len(batch.observations) + len(batch.covariates)
            if compact and compact_every_rows > 0 and buffered >= compact_every_rows:
                self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
                buffered = 0
        return ok, failed, rows

    def backfill(
        self, source_id: str, start_date: date, end_date: date, *,
        entity_ids: Sequence[str] | None = None, workers: int | None = None,
        refresh_catalog: bool = True, compact: bool = True, fail_fast: bool = False,
        compact_every_rows: int = DEFAULT_COMPACT_EVERY_ROWS,
    ) -> IngestSummary:
        """Idempotently backfill a source over `[start_date, end_date]` with checkpoint resume."""
        src = self.get_source(source_id)
        eff_workers = src.spec.default_workers if workers is None else workers
        _validate_backfill_args(eff_workers, compact_every_rows)
        run_id = self._state.start_ingest_run("backfill", source_id, self._now_epoch())
        if refresh_catalog:
            self.refresh_catalog(source_id)
        plan = src.plan_backfill(
            start_date, end_date, entity_ids=entity_ids, workers=eff_workers,
            known_entities=self._state.list_entities(source_id),
        )
        self._state.upsert_entities(plan.entities)
        done = self._state.list_completed_keys(source_id, plan.checkpoint_scope)
        pending = [u for u in plan.units if u.cursor_key not in done]
        ok, run_failed, rows = self._run_backfill_units(
            src, plan.checkpoint_scope, pending, eff_workers, run_id, fail_fast,
            compact=compact, compact_every_rows=compact_every_rows,
        )
        if compact:  # Always flush reconciled rows, including stranded rows from killed runs.
            self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
        skipped = len(plan.units) - len(pending)
        return self._finish_summary(run_id, source_id, "backfill", ok, skipped, plan.failed_count + run_failed, rows)

    def _build_poll_context(
        self, source_id: str, now: int, overlap_minutes: int, lookback_minutes: int,
        active_within_days: int, workers: int, entity_ids: Sequence[str] | None,
    ) -> PollContext:
        cp = self._state.get_checkpoint(source_id, "poll_cursor", "latest")
        return PollContext(
            now_utc=now, cursor=None if cp is None else cp.detail,
            known_entities=self._state.list_entities(source_id),
            overlap_minutes=overlap_minutes, lookback_minutes=lookback_minutes,
            active_within_days=active_within_days, workers=workers,
            entity_ids=None if entity_ids is None else tuple(entity_ids),
        )

    def poll(
        self, source_id: str, *, overlap_minutes: int = 15, lookback_minutes: int = 30,
        active_within_days: int = 14, workers: int | None = None, entity_ids: Sequence[str] | None = None,
    ) -> IngestSummary:
        """Poll recent live observations from a source implementing live updates."""
        src = self.get_source(source_id)
        if not src.spec.supports_live:
            raise ValueError(f"Source {source_id!r} does not support live polling")
        eff_workers = src.spec.default_workers if workers is None else workers
        if eff_workers < 1:
            raise ValueError(f"workers must be >= 1, got {eff_workers!r}")
        now = self._now_epoch()
        ctx = self._build_poll_context(
            source_id, now, overlap_minutes, lookback_minutes, active_within_days, eff_workers, entity_ids,
        )
        run_id = self._state.start_ingest_run("poll", source_id, now)
        try:
            res = src.fetch_live(ctx)
        except Exception as exc:
            self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", 0, str(exc))
            raise
        rows = self._persist_batch(res.batch)
        if res.new_cursor is not None:
            self._state.set_checkpoint(source_id, "poll_cursor", "latest", "done", now, res.new_cursor)
        return self._finish_summary(run_id, source_id, "poll", res.succeeded_items, 0, res.failed_items, rows)

    def _fetch_existing_live(
        self, source_id: str, start_utc: int, end_utc: int
    ) -> list[tuple[int, str, float | None, bool]]:
        with self._store.open_query_connection() as con:
            rows = con.execute(
                "SELECT timestamp_utc, entity_id, load_kw, is_missing FROM v_observations "
                "WHERE source = ? AND quality = 'live' AND timestamp_utc >= ? AND timestamp_utc < ?",
                [source_id, start_utc, end_utc],
            ).fetchall()
        return [(int(r[0]), str(r[1]), r[2], bool(r[3])) for r in rows]

    def _reconcile_unit(self, src: DataSource, unit: ReconcileUnit) -> str:
        sid = src.spec.source_id
        existing = self._state.get_checkpoint(sid, "reconcile_day", unit.cursor_key)
        if existing is not None and existing.status == "done":
            return "skipped"
        try:
            batch = src.fetch_reconcile_unit(unit)
        except requests.RequestException:
            return "failed"
        if batch is None:
            return "skipped"
        live_rows = self._fetch_existing_live(sid, unit.start_utc, unit.end_utc)
        now = self._now_epoch()
        audit = _compute_parity_audit(sid, unit.trading_date, now, live_rows, batch.observations)
        self._persist_batch(batch)
        self._state.record_reconciliation_audit(audit)
        self._state.set_checkpoint(sid, "reconcile_day", unit.cursor_key, "done", now)
        if unit.backfill_cursor_key is not None:
            self._state.set_checkpoint(sid, unit.backfill_scope, unit.backfill_cursor_key, "done", now)
        return "reconciled"

    def reconcile(
        self,
        *,
        days_back: int = 3,
        buffer_hours: int = 48,
        refresh_catalogs: bool = True,
        source_ids: Sequence[str] | None = None,
    ) -> ReconcileSummary:
        """Refresh catalogs, reconcile recent days with parity audit, and compact to Parquet."""
        if days_back < 0 or buffer_hours < 0:
            raise ValueError("days_back and buffer_hours must be >= 0")
        targets = tuple(self._sources) if source_ids is None else tuple(source_ids)
        for sid in targets:
            self.get_source(sid)
        reconciled = skipped = failed = 0
        now_dt = self._clock.now_utc()
        for sid in targets:
            src = self._sources[sid]
            if refresh_catalogs:
                self.refresh_catalog(sid)
            if src.spec.supports_reconcile and days_back > 0:
                for unit in src.plan_reconcile(now_dt, days_back):
                    outcome = self._reconcile_unit(src, unit)
                    reconciled += int(outcome == "reconciled")
                    skipped += int(outcome == "skipped")
                    failed += int(outcome == "failed")
        cutoff = align_5m_floor(self._now_epoch()) - buffer_hours * 3600
        comp = self._store.compact_from_sqlite(cutoff_utc=cutoff, prune_sqlite=True)
        return ReconcileSummary(reconciled, skipped, failed, comp.observations_compacted, comp.covariates_compacted)
