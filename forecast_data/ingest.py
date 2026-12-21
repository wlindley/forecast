from __future__ import annotations

import csv
import logging
import pathlib
import tempfile
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime

import requests

from forecast_common.clock import Clock
from forecast_common.files import advisory_file_lock
from forecast_common.validation import require_non_neg_int, require_pos_int
from forecast_data.models import (
    PIPELINE_LOCK_FILENAME, Entity, Observation, SourceBatch, align_5m_floor, clean_batch, to_epoch_utc,
)
from forecast_data.sources.base import (
    BackfillUnit, DataSource, PollContext, ReconcileUnit, SourceAuthError, SourceNotConfiguredError,
)
from forecast_data.state import ReconciliationAudit, StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore, ParquetBackfillWriter

DEFAULT_COMPACT_EVERY_ROWS = 10_000_000
_RECONCILE_FLUSH_EVERY_ROWS = 250_000
_LOGGER = logging.getLogger(__name__)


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
    failed_catalogs: int = 0


_PARITY_AUDIT_SQL = (
    "WITH incoming AS ("
    "SELECT timestamp_utc, entity_id, load_kw FROM read_csv('{csv_q}', header=false, "
    "columns={{'timestamp_utc': 'BIGINT', 'entity_id': 'VARCHAR', 'load_kw': 'DOUBLE'}})), "
    "live AS ("
    "SELECT timestamp_utc, entity_id, load_kw FROM v_observations "
    "WHERE source = ? AND quality = 'live' AND NOT is_missing AND load_kw IS NOT NULL "
    "AND timestamp_utc >= ? AND timestamp_utc < ?) "
    "SELECT COUNT(l.load_kw), COUNT(*) - COUNT(l.load_kw), "
    "MAX(ABS(i.load_kw - l.load_kw)), AVG(ABS(i.load_kw - l.load_kw)) "
    "FROM incoming i LEFT JOIN live l USING (timestamp_utc, entity_id)"
)


def _compute_parity_audit_sql(
    store: DuckDbParquetStore,
    source_id: str,
    unit: ReconcileUnit,
    reconciled_utc: int,
    rec_obs: Sequence[Observation],
) -> ReconciliationAudit:
    valid = [(o.timestamp_utc, o.entity_id, o.load_kw) for o in rec_obs if not o.is_missing and o.load_kw is not None]
    if not valid:
        return ReconciliationAudit(source_id, unit.trading_date, reconciled_utc, 0, 0, None, None)
    with tempfile.TemporaryDirectory(prefix="reconcile_audit_") as tmp:
        csv_path = pathlib.Path(tmp) / "incoming.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(valid)
        csv_q = str(csv_path).replace("'", "''")
        with store.open_query_connection(
            source=source_id, start_utc=unit.start_utc, end_utc=unit.end_utc,
            include_covariates=False, include_dimensions=False,
        ) as con:
            row = con.execute(
                _PARITY_AUDIT_SQL.format(csv_q=csv_q), [source_id, unit.start_utc, unit.end_utc]
            ).fetchone()
    assert row is not None
    matched, missing_live = int(row[0]), int(row[1])
    max_diff = None if row[2] is None else float(row[2])
    mean_diff = None if row[3] is None else float(row[3])
    return ReconciliationAudit(source_id, unit.trading_date, reconciled_utc, matched, missing_live, max_diff, mean_diff)


class _DirectReconcileCommitter:

    def __init__(
        self, state: StateDb, writer: ParquetBackfillWriter, source_id: str, lock_path: pathlib.Path,
        flush_every_rows: int = _RECONCILE_FLUSH_EVERY_ROWS,
    ) -> None:
        self._state = state
        self._writer = writer
        self._source_id = source_id
        self._lock_path = lock_path
        self._flush_every_rows = flush_every_rows
        self._pending: list[tuple[ReconcileUnit, ReconciliationAudit, int]] = []

    def stage(self, unit: ReconcileUnit, batch: SourceBatch, audit: ReconciliationAudit, now_utc: int) -> None:
        if batch.entities:
            with advisory_file_lock(self._lock_path):
                self._state.upsert_entities(batch.entities)
        self._writer.stage_batch(batch.observations, batch.covariates)
        self._pending.append((unit, audit, now_utc))
        if self._writer.staged_rows >= self._flush_every_rows:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        with advisory_file_lock(self._lock_path):
            self._writer.flush_all()
            for unit, audit, now_utc in self._pending:
                self._state.delete_live_window(self._source_id, unit.start_utc, unit.end_utc)
                self._state.record_reconciliation_audit(audit)
                self._state.set_checkpoint(self._source_id, "reconcile_day", unit.cursor_key, "done", now_utc)
                if unit.backfill_cursor_key is not None:
                    self._state.set_checkpoint(self._source_id, unit.backfill_scope, unit.backfill_cursor_key, "done", now_utc)
        self._pending.clear()


def _validate_backfill_args(workers: int, compact_every_rows: int) -> None:
    require_pos_int(workers, "workers")
    require_non_neg_int(compact_every_rows, "compact_every_rows")


def _safe_fetch_unit(source: DataSource, unit: BackfillUnit) -> tuple[BackfillUnit, SourceBatch | None, Exception | None]:
    try:
        return unit, source.fetch_backfill_unit(unit), None
    except requests.RequestException as exc:
        return unit, None, exc


class _DirectBackfillCommitter:

    def __init__(
        self, state: StateDb, writer: ParquetBackfillWriter, source_id: str, scope: str, max_staged_rows: int,
        lock_path: pathlib.Path,
    ) -> None:
        self._state = state
        self._writer = writer
        self._source_id = source_id
        self._scope = scope
        self._max_staged_rows = max_staged_rows
        self._lock_path = lock_path
        self._pending_units: list[tuple[str, int, set[tuple[str, int, int]]]] = []
        self._pending_entities: list[Entity] = []

    def _commit_ready(self, flushed: frozenset[tuple[str, int, int]]) -> None:
        ready_cps: list[tuple[str, str, str, str, int, str]] = []
        still_pending: list[tuple[str, int, set[tuple[str, int, int]]]] = []
        for key, ts, months in self._pending_units:
            months.difference_update(flushed)
            if not months:
                ready_cps.append((self._source_id, self._scope, key, "done", ts, ""))
            else:
                still_pending.append((key, ts, months))
        self._pending_units = still_pending
        if self._pending_entities and (ready_cps or not still_pending):
            self._state.upsert_entities(self._pending_entities)
            self._pending_entities.clear()
        if ready_cps:
            self._state.set_checkpoints(ready_cps)

    def flush_months(self, months: Iterable[tuple[str, int, int]]) -> None:
        target = frozenset(months)
        if not target:
            return
        with advisory_file_lock(self._lock_path):
            self._writer.flush_months(target)
            self._commit_ready(target)

    def flush_all(self) -> None:
        self.flush_months(self._writer.staged_months)
        if self._pending_entities:
            with advisory_file_lock(self._lock_path):
                self._state.upsert_entities(self._pending_entities)
                self._pending_entities.clear()

    def record(self, cursor_key: str, batch: SourceBatch, now_utc: int) -> int:
        touched = self._writer.stage_batch(batch.observations, batch.covariates)
        if batch.entities:
            self._pending_entities.extend(batch.entities)
        if not touched:
            with advisory_file_lock(self._lock_path):
                if self._pending_entities and not self._pending_units:
                    self._state.upsert_entities(self._pending_entities)
                    self._pending_entities.clear()
                self._state.set_checkpoint(self._source_id, self._scope, cursor_key, "done", now_utc)
            return len(batch.observations)
        self._pending_units.append((cursor_key, now_utc, set(touched)))
        min_ym = min(touched)
        completed = [ym for ym in self._writer.staged_months if ym < min_ym]
        if completed:
            self.flush_months(completed)
        if self._max_staged_rows > 0 and self._writer.staged_rows >= self._max_staged_rows:
            self.flush_all()
        return len(batch.observations)


class IngestService:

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

    def _lock_path(self) -> pathlib.Path:
        return self._store.data_dir / PIPELINE_LOCK_FILENAME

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
        src = self.get_source(source_id)
        catalog = src.fetch_catalog()
        with advisory_file_lock(self._lock_path()):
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
        it = iter(units)
        pool = ThreadPoolExecutor(max_workers=workers)
        in_flight: deque[Future[tuple[BackfillUnit, SourceBatch | None, Exception | None]]] = deque()
        try:
            for _ in range(workers * 2):
                nxt = next(it, None)
                if nxt is None:
                    break
                in_flight.append(pool.submit(_safe_fetch_unit, src, nxt))
            while in_flight:
                res = in_flight.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    in_flight.append(pool.submit(_safe_fetch_unit, src, nxt))
                yield res
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _handle_unit_failure(
        self, sid: str, scope: str, unit: BackfillUnit, err: Exception | None,
        run_id: int, rows: int, fail_fast: bool, committer: _DirectBackfillCommitter | None,
    ) -> None:
        if fail_fast and err is not None and committer is not None:
            committer.flush_all()
        with advisory_file_lock(self._lock_path()):
            self._state.set_checkpoint(sid, scope, unit.cursor_key, "failed", self._now_epoch(), str(err))
            if fail_fast and err is not None:
                self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", rows, str(err))
                raise err

    def _run_backfill_loop(
        self, src: DataSource, scope: str, pending: Sequence[BackfillUnit],
        workers: int, run_id: int, fail_fast: bool,
        *, committer: _DirectBackfillCommitter | None,
        on_batch: Callable[[str, SourceBatch, int], int],
    ) -> tuple[int, int, int]:
        ok = failed = rows = 0
        sid = src.spec.source_id
        for unit, batch, err in self._iter_unit_results(src, pending, workers):
            if err is not None or batch is None:
                failed += 1
                self._handle_unit_failure(sid, scope, unit, err, run_id, rows, fail_fast, committer)
                continue
            rows += on_batch(unit.cursor_key, clean_batch(batch, src.spec.hygiene), self._now_epoch())
            ok += 1
        return ok, failed, rows

    def _record_sqlite_batch(self, sid: str, scope: str, cursor_key: str, batch: SourceBatch, now_utc: int) -> int:
        with advisory_file_lock(self._lock_path()):
            written = self._persist_batch(batch)
            self._state.set_checkpoint(sid, scope, cursor_key, "done", now_utc)
        return written

    def _run_backfill_units(
        self, src: DataSource, scope: str, pending: Sequence[BackfillUnit],
        workers: int, run_id: int, fail_fast: bool, *, compact: bool, compact_every_rows: int,
    ) -> tuple[int, int, int]:
        sid = src.spec.source_id
        if not compact:
            return self._run_backfill_loop(
                src, scope, pending, workers, run_id, fail_fast, committer=None,
                on_batch=lambda key, batch, now: self._record_sqlite_batch(sid, scope, key, batch, now),
            )
        with self._store.open_backfill_writer() as writer:
            committer = _DirectBackfillCommitter(self._state, writer, sid, scope, compact_every_rows, self._lock_path())
            result = self._run_backfill_loop(
                src, scope, pending, workers, run_id, fail_fast, committer=committer, on_batch=committer.record,
            )
            committer.flush_all()
        return result

    def _mark_run_failed_if_running(self, run_id: int, detail: str) -> None:
        with advisory_file_lock(self._lock_path()):
            if any(r.run_id == run_id and r.status == "running" for r in self._state.list_ingest_runs()):
                self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", 0, detail)

    def _execute_backfill(
        self, src: DataSource, source_id: str, start_date: date, end_date: date,
        entity_ids: Sequence[str] | None, eff_workers: int, run_id: int,
        refresh_catalog: bool, compact: bool, fail_fast: bool, compact_every_rows: int,
    ) -> IngestSummary:
        if refresh_catalog:
            self.refresh_catalog(source_id)
        plan = src.plan_backfill(
            start_date, end_date, entity_ids=entity_ids, workers=eff_workers,
            known_entities=self._state.list_entities(source_id),
        )
        with advisory_file_lock(self._lock_path()):
            self._state.upsert_entities(plan.entities)
        done = self._state.list_completed_keys(source_id, plan.checkpoint_scope)
        pending = [u for u in plan.units if u.cursor_key not in done]
        ok, run_failed, rows = self._run_backfill_units(
            src, plan.checkpoint_scope, pending, eff_workers, run_id, fail_fast,
            compact=compact, compact_every_rows=compact_every_rows,
        )
        with advisory_file_lock(self._lock_path()):
            if compact:
                self._store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
            skipped = len(plan.units) - len(pending)
            return self._finish_summary(run_id, source_id, "backfill", ok, skipped, plan.failed_count + run_failed, rows)

    def backfill(
        self, source_id: str, start_date: date, end_date: date, *,
        entity_ids: Sequence[str] | None = None, workers: int | None = None,
        refresh_catalog: bool = True, compact: bool = True, fail_fast: bool = False,
        compact_every_rows: int = DEFAULT_COMPACT_EVERY_ROWS,
    ) -> IngestSummary:
        src = self.get_source(source_id)
        eff_workers = src.spec.default_workers if workers is None else workers
        _validate_backfill_args(eff_workers, compact_every_rows)
        with advisory_file_lock(self._lock_path()):
            run_id = self._state.start_ingest_run("backfill", source_id, self._now_epoch())
        try:
            return self._execute_backfill(
                src, source_id, start_date, end_date, entity_ids, eff_workers,
                run_id, refresh_catalog, compact, fail_fast, compact_every_rows,
            )
        except Exception as exc:
            self._mark_run_failed_if_running(run_id, str(exc))
            raise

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
        src = self.get_source(source_id)
        if not src.spec.supports_live:
            raise ValueError(f"Source {source_id!r} does not support live polling")
        eff_workers = require_pos_int(src.spec.default_workers if workers is None else workers, "workers")
        now = self._now_epoch()
        ctx = self._build_poll_context(
            source_id, now, overlap_minutes, lookback_minutes, active_within_days, eff_workers, entity_ids,
        )
        with advisory_file_lock(self._lock_path()):
            run_id = self._state.start_ingest_run("poll", source_id, now)
        try:
            res = src.fetch_live(ctx)
        except Exception as exc:
            with advisory_file_lock(self._lock_path()):
                self._state.finish_ingest_run(run_id, self._now_epoch(), "failed", 0, str(exc))
            raise
        cleaned = clean_batch(res.batch, src.spec.hygiene)
        with advisory_file_lock(self._lock_path()):
            rows = self._persist_batch(cleaned)
            if res.new_cursor is not None:
                self._state.set_checkpoint(source_id, "poll_cursor", "latest", "done", now, res.new_cursor)
            return self._finish_summary(run_id, source_id, "poll", res.succeeded_items, 0, res.failed_items, rows)

    def _reconcile_unit(self, src: DataSource, unit: ReconcileUnit, committer: _DirectReconcileCommitter) -> str:
        sid = src.spec.source_id
        existing = self._state.get_checkpoint(sid, "reconcile_day", unit.cursor_key)
        if existing is not None and existing.status == "done":
            return "skipped"
        try:
            batch = src.fetch_reconcile_unit(unit)
        except SourceNotConfiguredError:
            return "skipped"
        except SourceAuthError as exc:
            _LOGGER.warning("Reconcile auth error for %s on %s: %s", sid, unit.cursor_key, exc)
            return "failed"
        except requests.RequestException:
            return "failed"
        if batch is None:
            return "skipped"
        cleaned = clean_batch(batch, src.spec.hygiene)
        now = self._now_epoch()
        audit = _compute_parity_audit_sql(self._store, sid, unit, now, cleaned.observations)
        committer.stage(unit, cleaned, audit, now)
        return "reconciled"

    def _try_refresh_catalog(self, source_id: str) -> bool:
        try:
            self.refresh_catalog(source_id)
            return True
        except (requests.RequestException, ValueError, KeyError) as exc:
            _LOGGER.warning("Catalog refresh failed for %s during reconcile: %s", source_id, exc)
            return False

    def _reconcile_source(
        self, src: DataSource, now_dt: datetime, days_back: int, refresh_catalogs: bool
    ) -> tuple[int, int, int, int]:
        reconciled = skipped = failed = failed_catalogs = 0
        if refresh_catalogs and not self._try_refresh_catalog(src.spec.source_id):
            failed_catalogs = 1
        if src.spec.supports_reconcile and src.is_reconcile_configured and days_back > 0:
            with self._store.open_backfill_writer() as writer:
                committer = _DirectReconcileCommitter(self._state, writer, src.spec.source_id, self._lock_path())
                for unit in src.plan_reconcile(now_dt, days_back):
                    outcome = self._reconcile_unit(src, unit, committer)
                    reconciled += int(outcome == "reconciled")
                    skipped += int(outcome == "skipped")
                    failed += int(outcome == "failed")
                committer.flush()
        return reconciled, skipped, failed, failed_catalogs

    def reconcile(
        self,
        *,
        days_back: int = 3,
        buffer_hours: int = 48,
        refresh_catalogs: bool = True,
        source_ids: Sequence[str] | None = None,
    ) -> ReconcileSummary:
        require_non_neg_int(days_back, "days_back")
        require_non_neg_int(buffer_hours, "buffer_hours")
        targets = tuple(self._sources) if source_ids is None else tuple(source_ids)
        for sid in targets:
            self.get_source(sid)
        reconciled = skipped = failed = failed_catalogs = 0
        now_dt = self._clock.now_utc()
        for sid in targets:
            r, s, f, fc = self._reconcile_source(self._sources[sid], now_dt, days_back, refresh_catalogs)
            reconciled, skipped, failed, failed_catalogs = reconciled + r, skipped + s, failed + f, failed_catalogs + fc
        cutoff = align_5m_floor(self._now_epoch()) - buffer_hours * 3600
        with advisory_file_lock(self._lock_path()):
            comp = self._store.compact_from_sqlite(cutoff_utc=cutoff, prune_sqlite=True)
        return ReconcileSummary(
            reconciled, skipped, failed, comp.observations_compacted, comp.covariates_compacted, failed_catalogs,
        )
