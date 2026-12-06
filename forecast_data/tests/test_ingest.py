"""Boundary tests for generic `IngestService` with fake and built-in `DataSource` adapters."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from collections.abc import Sequence
from datetime import date, datetime, timezone

from forecast_data.ingest import IngestService
from forecast_data.models import (
    CatalogBatch, Covariate, CovariateSpec, Entity, HierarchyEntry,
    HierarchyLevel, Observation, Quality, RollupAgg, SourceBatch, SourceSpec,
    to_epoch_utc,
)
from forecast_data.sources.base import (
    BackfillPlan, BackfillUnit, PollBatch, PollContext, ReconcileUnit, SourceAuthError,
)
from forecast_data.sources.heatpump import HeatpumpClient, HeatpumpSource
from forecast_data.sources.nz_emi import NzEmiSource
from forecast_data.sources.nz_emi_hist import DEFAULT_NSP_DIR_URL, NzEmiHistoricalClient, dispatch_csv_url
from forecast_data.sources.nz_emi_live import NzEmiLiveClient
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeClock, FakeHttpClient, make_http_error

_NSP_DIR_HTML = b'<a href="20261204_NetworkSupplyPointsTable.csv">nsp</a>'
_NSP_CSV = (
    "POC code,Network participant,Island,Network reporting region,Zone,"
    "Reconciliation type,Start date,End date,Embedded under POC code\n"
    "OTA2201,VECT,NI,Auckland,1,GN,2020-09-10,,\n"
).encode("utf-8")


class _FakeSource:
    """Minimal fake `DataSource` proving `IngestService` is source-agnostic."""

    def __init__(self, *, fail_once_key: str | None = None) -> None:
        self._spec = SourceSpec(
            source_id="grid_sim", display_name="Grid Sim", timezone="UTC", earliest_date=date(2026, 12, 1),
            covariates=(CovariateSpec("wind_kw", "Wind (kW)", RollupAgg.SUM),),
            hierarchy_levels=(HierarchyLevel("total", "Total", default_key="ALL"),),
            supports_live=True, supports_reconcile=True,
        )
        self._fail_once = fail_once_key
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
        self.fetched_units.append(unit.cursor_key)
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
        self.assertEqual(self.state.get_checkpoint("grid_sim", "backfill_day", "2026-12-01").status, "done")
        self.assertEqual(self.state.get_checkpoint("grid_sim", "backfill_day", "2026-12-02").status, "failed")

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


if __name__ == "__main__":
    unittest.main()
