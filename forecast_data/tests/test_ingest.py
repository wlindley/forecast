"""Boundary tests for `forecast_data.ingest` (`IngestService`)."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.ingest import IngestService
from forecast_data.models import Source, to_epoch_utc
from forecast_data.sources.heatpump import HeatpumpClient
from forecast_data.sources.nz_emi_hist import (
    DEFAULT_NSP_DIR_URL, NzEmiHistoricalClient, dispatch_csv_url,
)
from forecast_data.sources.nz_emi_live import NzEmiAuthError, NzEmiLiveClient
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeClock, FakeHttpClient, make_http_error

_NSP_DIR_HTML = b'<a href="20261204_NetworkSupplyPointsTable.csv">nsp</a>'
_NSP_CSV = (
    "POC code,Network participant,Island,Network reporting region,Zone,"
    "Reconciliation type,Start date,End date,Embedded under POC code\n"
    "OTA2201,VECT,NI,Auckland,1,GN,2020-09-10,,\n"
).encode("utf-8")


def _dispatch_csv(day: date, load_mw: float, iso_interval: str) -> bytes:
    header = (
        "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
        "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
    )
    row = f"{day.isoformat()},1,{iso_interval},RTD,OTA2201,N/A,{load_mw},0.0,65.0,N,N\n"
    return (header + row).encode("utf-8")


class IngestServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.state = StateDb(self.data_dir / "state.sqlite")
        self.store = DuckDbParquetStore(self.data_dir)
        # 2026-12-03T12:00:00Z == 2026-12-04T01:00:00+13:00 (NZ date 2026-12-04)
        self.clock = FakeClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))

    def tearDown(self) -> None:
        self.state.close()
        self._tmp.cleanup()

    def test_nz_backfill_skips_completed_and_resumes_after_http_failure(self) -> None:
        d1, d2 = date(2026, 12, 1), date(2026, 12, 2)
        u1, u2 = dispatch_csv_url(d1), dispatch_csv_url(d2)
        nsp_csv_url = f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv"
        attempts = {"d2": 0}

        def handler(url: str, _hdrs: object) -> bytes:
            routes = {
                DEFAULT_NSP_DIR_URL: _NSP_DIR_HTML,
                nsp_csv_url: _NSP_CSV,
                u1: _dispatch_csv(d1, 1.5, "2026-12-01T00:00:00+13:00"),
            }
            if url in routes:
                return routes[url]
            if url == u2:
                attempts["d2"] += 1
                if attempts["d2"] == 1:
                    raise make_http_error(503, url)
                return _dispatch_csv(d2, 2.5, "2026-12-02T00:00:00+13:00")
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=handler)
        svc = IngestService(self.state, self.store, self.clock, nz_hist=NzEmiHistoricalClient(http))

        # Run 1: d1 succeeds, d2 fails with 503; Run 2 skips d1 and retries only d2.
        s1 = svc.backfill_nz(d1, d2)
        self.assertEqual((s1.succeeded_items, s1.failed_items, s1.skipped_items), (1, 1, 0))
        self.assertEqual(self.state.get_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-02").status, "failed")
        calls_before = len(http.calls)
        s2 = svc.backfill_nz(d1, d2, refresh_nsp=False)
        self.assertEqual((s2.succeeded_items, s2.failed_items, s2.skipped_items), (1, 0, 1))
        self.assertEqual([c.url for c in http.calls[calls_before:]], [u2])
        with self.store.open_query_connection() as con:
            loads = con.execute(
                "SELECT load_kw FROM v_observations WHERE source='nz_emi' AND NOT is_missing ORDER BY timestamp_utc"
            ).fetchall()
        self.assertEqual(loads, [(1500.0,), (2500.0,)])

    def test_heatpump_backfill_and_live_poll(self) -> None:
        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        t1 = t0 + 3600
        catalog = json.dumps([
            {"id": 10, "location": "Bristol", "last_updated": t1 - 300},
            {"id": 11, "location": "OldSite", "last_updated": t0 - 30 * 86400},
        ]).encode("utf-8")
        avail_10 = json.dumps({
            "feeds": {"heatpump_elec": {"start_time": t0, "end_time": t1, "interval": 10, "unit": "W"}}
        }).encode("utf-8")
        avail_11 = json.dumps({"success": False}).encode("utf-8")
        ts_payload = json.dumps({"heatpump_elec": [[t0, 2000.0], [t0 + 300, 2500.0]]}).encode("utf-8")

        def handler(url: str, _hdrs: object) -> bytes:
            if url.endswith("/system/list/public.json"):
                return catalog
            if "timeseries/available?id=10" in url:
                return avail_10
            if "timeseries/available?id=11" in url:
                return avail_11
            if "timeseries/data" in url:
                return ts_payload
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=handler)
        svc = IngestService(self.state, self.store, self.clock, heatpump=HeatpumpClient(http))
        self.assertEqual((svc.backfill_heatpump(t0, t1, workers=1).succeeded_items, 0), (1, 0))
        self.assertEqual(svc.backfill_heatpump(t0, t1, workers=1).skipped_items, 1)
        calls_before = len(http.calls)
        poll = svc.poll_heatpump(lookback_minutes=60, active_within_days=14, workers=1)
        self.assertEqual((poll.succeeded_items, poll.failed_items), (1, 0))
        self.assertTrue(all("id=10" in c.url for c in http.calls[calls_before:]))

    def test_nz_live_poll_advances_cursor_and_reconcile_records_parity_audit(self) -> None:
        # 2026-12-02T00:00:00+13:00 == 2026-12-01T11:00:00Z
        ts_slot0 = to_epoch_utc(datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc))
        ts_slot1 = ts_slot0 + 300
        d_rec = date(2026, 12, 2)
        nsp_csv_url = f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv"
        live_json = json.dumps([{
            "FiveMinuteIntervalDatetime": "2026-12-02T00:00:00",
            "RunDateTime": "2026-12-01T11:00:05Z",
            "PointOfConnectionCode": "OTA2201",
            "SPDLoadMegawatt": 1.4, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 60.0,
        }]).encode("utf-8")
        # Historical CSV has slot0 (1.5 MW -> 100 kW diff vs 1.4 MW live) AND slot1 (2.0 MW -> missing in live!).
        csv_body = (
            "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
            "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
            "2026-12-02,1,2026-12-02T00:00:00+13:00,RTD,OTA2201,N/A,1.5,0.0,65.0,N,N\n"
            "2026-12-02,1,2026-12-02T00:05:00+13:00,RTD,OTA2201,N/A,2.0,0.0,65.0,N,N\n"
        ).encode("utf-8")

        def handler(url: str, _hdrs: object) -> bytes:
            if "real-time-dispatch" in url:
                return live_json
            routes = {DEFAULT_NSP_DIR_URL: _NSP_DIR_HTML, nsp_csv_url: _NSP_CSV, dispatch_csv_url(d_rec): csv_body}
            if url in routes:
                return routes[url]
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=handler)
        with self.assertRaises(NzEmiAuthError):
            IngestService(self.state, self.store, self.clock).poll_nz_live()

        self.clock = FakeClock(datetime.fromtimestamp(ts_slot1, tz=timezone.utc))
        svc = IngestService(
            self.state, self.store, self.clock,
            nz_hist=NzEmiHistoricalClient(http),
            nz_live=NzEmiLiveClient(http, api_key="secret"),
        )
        p1 = svc.poll_nz_live()
        self.assertEqual(p1.succeeded_items, 1)
        self.assertEqual(self.state.get_checkpoint(Source.NZ_EMI, "poll_cursor", "latest").detail, str(ts_slot0))

        self.clock.advance(2 * 86400)
        rec = svc.reconcile(nz_days_back=2, buffer_hours=12)
        self.assertEqual(rec.reconciled_days, 1)
        self.assertGreater(rec.compacted_observations, 0)
        audits = self.state.list_reconciliation_audits()
        self.assertEqual(len(audits), 1)
        self.assertEqual((audits[0].trading_date, audits[0].matched_slots, audits[0].missing_live_slots), (d_rec, 1, 1))
        self.assertAlmostEqual(audits[0].max_abs_diff_kw, 100.0)
        self.assertAlmostEqual(audits[0].mean_abs_diff_kw, 100.0)
        # Verify reconciled value replaced live value in unified view.
        with self.store.open_query_connection() as con:
            row = con.execute(
                "SELECT load_kw, quality FROM v_observations WHERE source='nz_emi' AND timestamp_utc=?", [ts_slot0]
            ).fetchone()
        self.assertEqual(row, (1500.0, "reconciled"))
        # Second reconcile skips already-reconciled and 404 days cleanly.
        rec2 = svc.reconcile(nz_days_back=2, buffer_hours=12, refresh_catalogs=False)
        self.assertEqual((rec2.reconciled_days, rec2.skipped_days, rec2.failed_days), (0, 2, 0))

    def test_backfill_fail_fast_raises_and_preserves_prior_checkpoints(self) -> None:
        d1, d2 = date(2026, 12, 1), date(2026, 12, 2)
        http = FakeHttpClient({
            dispatch_csv_url(d1): _dispatch_csv(d1, 1.0, "2026-12-01T00:00:00+13:00"),
            dispatch_csv_url(d2): make_http_error(500, dispatch_csv_url(d2)),
        })
        svc = IngestService(self.state, self.store, self.clock, nz_hist=NzEmiHistoricalClient(http))
        with self.assertRaises(Exception):
            svc.backfill_nz(d1, d2, refresh_nsp=False, fail_fast=True)
        self.assertEqual(self.state.get_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-01").status, "done")
        self.assertEqual(self.state.get_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-02").status, "failed")


if __name__ == "__main__":
    unittest.main()
