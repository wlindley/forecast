"""Boundary tests for generic `IngestService` with fake and built-in `DataSource` adapters."""
from __future__ import annotations

import json
import pathlib
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone

from forecast_data.ingest import IngestService
from forecast_data.models import (
    CatalogBatch, Covariate, CovariateSpec, Entity, HierarchyEntry,
    HierarchyLevel, Observation, Quality, RollupAgg, SourceBatch, SourceSpec,
    to_epoch_utc,
)
from forecast_data.sources.base import (
    BackfillPlan, BackfillUnit, DataSource, PollBatch, PollContext, ReconcileUnit, SourceAuthError,
)
from forecast_data.sources.heatpump import HeatpumpClient, HeatpumpSource
from forecast_data.sources.nz_emi import NzEmiSource
from forecast_data.sources.nz_emi_hist import DEFAULT_NSP_DIR_URL, NzEmiHistoricalClient, dispatch_csv_url
from forecast_data.sources.nz_emi_live import NzEmiLiveClient
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_common.testing import FakeClock
from forecast_data.tests.fakes import FakeHttpClient, make_http_error

_NSP_DIR_HTML = b'<a href="20261204_NetworkSupplyPointsTable.csv">nsp</a>'
_NSP_CSV = (
    "POC code,Network participant,Island,Network reporting region,Zone,"
    "Reconciliation type,Start date,End date,Embedded under POC code\n"
    "OTA2201,VECT,NI,Auckland,1,GN,2020-09-10,,\n"
).encode("utf-8")


class _FakeSource(DataSource):
    """Minimal fake `DataSource` proving `IngestService` is source-agnostic."""

    def __init__(
        self,
        *,
        fail_once_key: str | None = None,
        on_fetch: Callable[[str], None] | None = None,
    ) -> None:
        self._spec = SourceSpec(
            source_id="grid_sim", display_name="Grid Sim", timezone="UTC", earliest_date=date(2026, 12, 1),
            covariates=(CovariateSpec("wind_kw", "Wind (kW)", RollupAgg.SUM),),
            hierarchy_levels=(HierarchyLevel("total", "Total", default_key="ALL"),),
            supports_live=True, supports_reconcile=True,
        )
        self._fail_once = fail_once_key
        self._on_fetch = on_fetch
        self._lock = threading.Lock()
        self.fetched_units: list[str] = []

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    def fetch_catalog(self) -> CatalogBatch:
        return CatalogBatch(
            entities=(Entity("grid_sim", "N1", "Node 1"),),
            hierarchy=(HierarchyEntry("grid_sim", "N1", "total", "ALL", date(2026, 1, 1)),),
        )

    def plan_backfill(
        self, start_date: date, end_date: date, *, entity_ids: Sequence[str] | None = None,
        workers: int = 1, known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan:
        del entity_ids, workers, known_entities
        units = tuple(
            BackfillUnit(date.fromordinal(o).isoformat(), date.fromordinal(o))
            for o in range(start_date.toordinal(), end_date.toordinal() + 1)
        )
        return BackfillPlan("backfill_day", units)

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        with self._lock:
            self.fetched_units.append(unit.cursor_key)
        if self._on_fetch is not None:
            self._on_fetch(unit.cursor_key)
        if self._fail_once == unit.cursor_key:
            self._fail_once = None
            raise make_http_error(503, f"https://sim/{unit.cursor_key}")
        day: date = unit.payload  # type: ignore[assignment]
        ts = to_epoch_utc(datetime(day.year, day.month, day.day, tzinfo=timezone.utc))
        return SourceBatch(
            observations=(Observation(ts, "grid_sim", "N1", 100.0 + day.day, False, Quality.RECONCILED),),
            covariates=(Covariate(ts, "grid_sim", "N1", "wind_kw", 25.0, Quality.RECONCILED),),
        )

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        ts = to_epoch_utc(datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc))
        return PollBatch(SourceBatch(
            observations=(Observation(ts, "grid_sim", "N1", 90.0, False, Quality.LIVE),),
            covariates=(Covariate(ts, "grid_sim", "N1", "wind_kw", 20.0, Quality.LIVE),),
            entities=(Entity("grid_sim", "N1", "Node 1", last_seen_utc=ts),),
        ), new_cursor=str(ts))

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        del now_utc, days_back
        ts = to_epoch_utc(datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc))
        return (ReconcileUnit("2026-12-03", date(2026, 12, 3), ts, ts + 600, "backfill_day", "2026-12-03"),)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        return SourceBatch(observations=(
            Observation(unit.start_utc, "grid_sim", "N1", 100.0, False, Quality.RECONCILED),
            Observation(unit.start_utc + 300, "grid_sim", "N1", 120.0, False, Quality.RECONCILED),
        ))


class IngestServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.state = StateDb(self.data_dir / "state.sqlite")
        self.store = DuckDbParquetStore(self.data_dir)
        self.clock = FakeClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))

    def tearDown(self) -> None:
        self.state.close()
        self._tmp.cleanup()

    def test_generic_source_backfill_resume_fail_fast_poll_and_reconcile(self) -> None:
        d1, d2 = date(2026, 12, 1), date(2026, 12, 2)
        src = _FakeSource(fail_once_key="2026-12-02")
        svc = IngestService(self.state, self.store, self.clock, {"grid_sim": src})

        # Fail-fast raises on d2 while preserving d1 checkpoint.
        with self.assertRaises(Exception):
            svc.backfill("grid_sim", d1, d2, fail_fast=True)
        cp1 = self.state.get_checkpoint("grid_sim", "backfill_day", "2026-12-01")
        cp2 = self.state.get_checkpoint("grid_sim", "backfill_day", "2026-12-02")
        assert cp1 is not None and cp2 is not None
        self.assertEqual(cp1.status, "done")
        self.assertEqual(cp2.status, "failed")

        # Second run skips d1 and completes d2 without refetching d1.
        src.fetched_units.clear()
        s2 = svc.backfill("grid_sim", d1, d2, refresh_catalog=False)
        self.assertEqual((s2.succeeded_items, s2.skipped_items, s2.failed_items), (1, 1, 0))
        self.assertEqual(src.fetched_units, ["2026-12-02"])

        # Live poll updates cursor; reconcile computes (source, trading_date) parity audit.
        p1 = svc.poll("grid_sim")
        self.assertEqual(p1.succeeded_items, 1)
        self.assertIsNotNone(self.state.get_checkpoint("grid_sim", "poll_cursor", "latest"))
        rec = svc.reconcile(days_back=1, buffer_hours=12)
        self.assertEqual(rec.reconciled_days, 1)
        audits = self.state.list_reconciliation_audits("grid_sim")
        self.assertEqual((audits[0].source, audits[0].matched_slots, audits[0].missing_live_slots), ("grid_sim", 1, 1))
        self.assertAlmostEqual(audits[0].max_abs_diff_kw or 0.0, 10.0)

    def test_nz_live_poll_and_reconcile_end_to_end(self) -> None:
        ts_slot0 = to_epoch_utc(datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc))
        d_rec = date(2026, 12, 2)
        nsp_csv_url = f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv"
        live_json = json.dumps([{
            "FiveMinuteIntervalDatetime": "2026-12-02T00:00:00",
            "RunDateTime": "2026-12-01T11:00:05Z",
            "PointOfConnectionCode": "OTA2201",
            "SPDLoadMegawatt": 1.4, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 60.0,
        }]).encode("utf-8")
        csv_body = (
            "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
            "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
            "2026-12-02,1,2026-12-02T00:00:00+13:00,RTD,OTA2201,N/A,1.5,0.0,65.0,N,N\n"
        ).encode("utf-8")

        def handler(url: str, _hdrs: object) -> bytes:
            if "real-time-dispatch" in url:
                return live_json
            routes = {DEFAULT_NSP_DIR_URL: _NSP_DIR_HTML, nsp_csv_url: _NSP_CSV, dispatch_csv_url(d_rec): csv_body}
            if url in routes:
                return routes[url]
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=handler)
        no_key = IngestService(self.state, self.store, self.clock, {"nz_emi": NzEmiSource(NzEmiHistoricalClient(http))})
        with self.assertRaises(SourceAuthError):
            no_key.poll("nz_emi")

        svc = IngestService(
            self.state, self.store, FakeClock(datetime.fromtimestamp(ts_slot0 + 300, tz=timezone.utc)),
            {"nz_emi": NzEmiSource(NzEmiHistoricalClient(http), NzEmiLiveClient(http, "secret"))},
        )
        self.assertEqual(svc.poll("nz_emi").succeeded_items, 1)
        svc._clock.advance(2 * 86400)  # type: ignore[attr-defined]
        rec = svc.reconcile(days_back=2, buffer_hours=12)
        self.assertEqual((rec.reconciled_days, rec.skipped_days), (1, 1))
        self.assertEqual(svc.reconcile(days_back=2, buffer_hours=12, refresh_catalogs=False).skipped_days, 2)

    def test_heatpump_backfill_and_live_poll_end_to_end(self) -> None:
        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        catalog = json.dumps([
            {"id": 10, "location": "Bristol", "last_updated": t0 + 3300},
            {"id": 11, "location": "OldSite", "last_updated": t0 - 30 * 86400},
        ]).encode()
        avail_10 = json.dumps({"feeds": {"heatpump_elec": {"start_time": t0, "end_time": t0 + 3600}}}).encode()
        ts_payload = json.dumps({"heatpump_elec": [[t0, 2000.0]]}).encode()

        def handler(url: str, _hdrs: object) -> bytes:
            if url.endswith("/system/list/public.json"):
                return catalog
            if "timeseries/available?id=10" in url:
                return avail_10
            if "timeseries/available?id=11" in url:
                return b'{"success": false}'
            if "timeseries/data" in url:
                return ts_payload
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=handler)
        svc = IngestService(self.state, self.store, self.clock, {"heatpump": HeatpumpSource(HeatpumpClient(http))})
        self.assertEqual(svc.backfill("heatpump", date(2026, 12, 3), date(2026, 12, 3), workers=1).succeeded_items, 1)
        self.assertEqual(svc.backfill("heatpump", date(2026, 12, 3), date(2026, 12, 3), workers=1).skipped_items, 1)
        calls_before = len(http.calls)
        self.assertEqual(svc.poll("heatpump", lookback_minutes=60, active_within_days=14, workers=1).succeeded_items, 1)
        self.assertTrue(all("id=10" in c.url for c in http.calls[calls_before:]))

    def test_backfill_compacts_periodically_and_flushes_stranded_rows_on_resume(self) -> None:
        mid_run_parquet_exists: list[bool] = []
        target_part = self.store.partition_path("observations", "grid_sim", 2026, 12)

        def _check_mid_run(key: str) -> None:
            if key == "2026-12-03":
                mid_run_parquet_exists.append(target_part.is_file())

        src = _FakeSource(on_fetch=_check_mid_run)
        svc = IngestService(self.state, self.store, self.clock, {"grid_sim": src})
        with self.assertRaises(ValueError):
            svc.backfill("grid_sim", date(2026, 12, 1), date(2026, 12, 1), compact_every_rows=-1)

        summary = svc.backfill("grid_sim", date(2026, 12, 1), date(2026, 12, 4), compact_every_rows=2)
        self.assertEqual((summary.succeeded_items, summary.failed_items), (4, 0))
        self.assertEqual(mid_run_parquet_exists, [True])
        self.assertEqual(self.state.fetch_live_observations("grid_sim", 0, 2_000_000_000), ())

        # Stranded reconciled row in SQLite from a previously killed run is compacted even when ok == 0.
        stranded_ts = to_epoch_utc(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc))
        self.state.upsert_observations([Observation(stranded_ts, "grid_sim", "N1", 77.0, False, Quality.RECONCILED)])
        resumed = svc.backfill("grid_sim", date(2026, 12, 1), date(2026, 12, 4), refresh_catalog=False)
        self.assertEqual((resumed.succeeded_items, resumed.skipped_items), (0, 4))
        self.assertEqual(self.state.fetch_live_observations("grid_sim", 0, 2_000_000_000), ())
        self.assertTrue(self.store.partition_path("observations", "grid_sim", 2026, 11).is_file())

    def test_backfill_worker_pool_bounds_in_flight_units(self) -> None:
        src = _FakeSource()
        svc = IngestService(self.state, self.store, self.clock, {"grid_sim": src})
        plan = src.plan_backfill(date(2026, 12, 1), date(2026, 12, 10))
        it = iter(svc._iter_unit_results(src, plan.units, workers=2))
        first = next(it)
        time.sleep(0.05)
        # At most 1 consumed + workers*2 (4) in-flight futures may have started while consumer pauses.
        self.assertLessEqual(len(src.fetched_units), 5)
        remaining = list(it)
        self.assertEqual(len(remaining) + 1, len(plan.units))
        self.assertEqual([u.cursor_key for u, _, _ in [first, *remaining]], [u.cursor_key for u in plan.units])

    def test_direct_backfill_flushes_by_month_bypasses_sqlite_and_crash_resumes(self) -> None:
        oct_part = self.store.partition_path("observations", "grid_sim", 2026, 10)
        nov_part = self.store.partition_path("observations", "grid_sim", 2026, 11)
        snapshots: dict[str, tuple[bool, bool, int, frozenset[str]]] = {}
        crash_once = {"armed": True}

        class _StraddleSource(_FakeSource):
            def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
                with self._lock:
                    self.fetched_units.append(unit.cursor_key)
                snapshots[unit.cursor_key] = (
                    oct_part.is_file(),
                    nov_part.is_file(),
                    len(state_ref.fetch_live_observations("grid_sim", 0, 2_000_000_000)),
                    state_ref.list_completed_keys("grid_sim", "backfill_day"),
                )
                if unit.cursor_key == "2026-11-03" and crash_once["armed"]:
                    crash_once["armed"] = False
                    raise RuntimeError("simulated mid-month crash")
                day: date = unit.payload  # type: ignore[assignment]
                ts = to_epoch_utc(datetime(day.year, day.month, day.day, tzinfo=timezone.utc))
                obs = [Observation(ts, "grid_sim", "N1", 100.0 + day.day, False, Quality.RECONCILED)]
                if day == date(2026, 11, 1):
                    # Straddle Oct 31 23:00Z + Nov 1 00:00Z like NZ EMI UTC+13 trading days.
                    obs.insert(0, Observation(ts - 3600, "grid_sim", "N1", 99.0, False, Quality.RECONCILED))
                return SourceBatch(tuple(obs), (Covariate(ts, "grid_sim", "N1", "wind_kw", 25.0, Quality.RECONCILED),))

        state_ref = self.state
        src = _StraddleSource()
        svc = IngestService(self.state, self.store, self.clock, {"grid_sim": src})
        with self.assertRaises(RuntimeError):
            svc.backfill("grid_sim", date(2026, 10, 30), date(2026, 11, 3), workers=1)

        # Before 2026-11-02: Oct not flushed yet, SQLite live buffer untouched.
        self.assertEqual(snapshots["2026-11-01"], (False, False, 0, frozenset()))
        self.assertEqual(snapshots["2026-11-02"], (False, False, 0, frozenset()))
        # Once 2026-11-02 completes, Oct flushes & commits Oct-only units, while straddling Nov 1 waits for Nov flush.
        self.assertEqual(snapshots["2026-11-03"], (True, False, 0, frozenset({"2026-10-30", "2026-10-31"})))
        self.assertEqual(self.state.list_completed_keys("grid_sim", "backfill_day"), frozenset({"2026-10-30", "2026-10-31"}))

        # Resume skips Oct units and finishes Nov cleanly with zero rows ever staged in SQLite.
        src.fetched_units.clear()
        resumed = svc.backfill("grid_sim", date(2026, 10, 30), date(2026, 11, 3), workers=1, refresh_catalog=False)
        self.assertEqual((resumed.succeeded_items, resumed.skipped_items, resumed.failed_items), (3, 2, 0))
        self.assertEqual(src.fetched_units, ["2026-11-01", "2026-11-02", "2026-11-03"])
        self.assertEqual(self.state.fetch_live_observations("grid_sim", 0, 2_000_000_000), ())
        with self.store.open_query_connection() as con:
            row = con.execute("SELECT COUNT(*) FROM v_observations WHERE source = 'grid_sim'").fetchone()
            assert row is not None
            self.assertEqual(row[0], 6)

        # compact=False keeps rows staged in SQLite without writing Parquet.
        svc_noc = IngestService(self.state, self.store, self.clock, {"grid_sim": _FakeSource()})
        svc_noc.backfill("grid_sim", date(2026, 12, 1), date(2026, 12, 1), workers=1, compact=False, refresh_catalog=False)
        self.assertEqual(len(self.state.fetch_live_observations("grid_sim", 0, 2_000_000_000)), 1)
        self.assertFalse(self.store.partition_path("observations", "grid_sim", 2026, 12).is_file())


if __name__ == "__main__":
    unittest.main()
