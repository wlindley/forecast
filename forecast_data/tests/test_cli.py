from __future__ import annotations

import io
import json
import pathlib
import subprocess
import tempfile
import threading
import unittest
from collections.abc import Sequence
from datetime import date, datetime, timezone

import requests

from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.cli import main
from forecast_data.hygiene import LoadBoundsCleaner, SourceHygienePolicy
from forecast_data.models import (
    CatalogBatch, Entity, Observation, Quality, SourceBatch, SourceSpec, to_epoch_utc,
)
from forecast_data.storage import DuckDbParquetStore
from forecast_data.sources.base import (
    BackfillPlan, BackfillUnit, DataSource, PollBatch, PollContext, ReconcileUnit,
)
from forecast_data.sources.nyiso_client import pal_csv_url
from forecast_data.sources.nz_emi_hist import DEFAULT_NSP_DIR_URL, dispatch_csv_url
from forecast_data.sources.registry import SourceRegistry, default_registry
from forecast_data.state import StateDb
from forecast_data.web import ForecastHttpServer
from forecast_common.testing import FakeClock
from forecast_data.tests.fakes import FakeHttpClient, FakeObjectStore, make_http_error

_NSP_HTML = b'<a href="20261204_NetworkSupplyPointsTable.csv">nsp</a>'
_NSP_CSV = (
    "POC code,Network participant,Island,Network reporting region,Zone,"
    "Reconciliation type,Start date,End date,Embedded under POC code\n"
    "OTA2201,VECT,NI,Auckland,1,GN,2020-09-10,,\n"
).encode("utf-8")
_DISPATCH_CSV = (
    "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
    "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
    "2026-12-01,1,2026-12-01T00:00:00+13:00,RTD,OTA2201,N/A,1.2,0.0,50.0,N,N\n"
).encode("utf-8")


class _FailingObjectStore(ObjectStore):

    def __init__(self, error: subprocess.CalledProcessError) -> None:
        self._error = error

    def rsync(self, src: str | pathlib.Path, dst: str | pathlib.Path, *, delete_unmatched: bool = False) -> None:
        raise self._error

    def cp(self, src: str | pathlib.Path, dst: str | pathlib.Path) -> None:
        raise self._error

    def ls(self, remote_prefix: str) -> tuple[str, ...]:
        raise self._error


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.clock = FakeClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(
        self,
        argv: list[str],
        *,
        http: FakeHttpClient | None = None,
        object_store: ObjectStore | None = None,
        env: dict[str, str] | None = None,
        registry: SourceRegistry | None = None,
        data_dir: pathlib.Path | None = None,
    ) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = main(
            ["--data-dir", str(data_dir or self.data_dir), *argv],
            http=http or FakeHttpClient(),
            object_store=object_store or FakeObjectStore(),
            clock=self.clock, env=env or {}, registry=registry, stdout=out, stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_backfill_nz_subcommand_dispatches_and_returns_zero(self) -> None:
        d1 = date(2026, 12, 1)
        http = FakeHttpClient({
            DEFAULT_NSP_DIR_URL: _NSP_HTML,
            f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv": _NSP_CSV,
            dispatch_csv_url(d1): _DISPATCH_CSV,
        })
        code, out, err = self._run(["backfill", "--source", "nz_emi", "--start", "2026-12-01", "--end", "2026-12-01"], http=http)
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["results"][0]["succeeded_items"], 1)

    def test_poll_nz_without_api_key_returns_exit_code_one(self) -> None:
        code, _out, err = self._run(["poll", "--source", "nz_emi"], env={})
        self.assertEqual(code, 1)
        self.assertIn("NZ_EMI_API_KEY", err)

    def test_poll_heatpump_and_reconcile_and_compact_subcommands(self) -> None:
        ts_old = to_epoch_utc(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.data_dir / "state.sqlite") as db:
            db.upsert_observations([Observation(ts_old, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED)])

        def handler(url: str, _hdrs: object) -> bytes:
            if url.endswith("/system/list/public.json"):
                return json.dumps([{"id": 5, "location": "York", "last_updated": to_epoch_utc(self.clock.now_utc())}]).encode()
            if "timeseries/data" in url:
                return json.dumps({"heatpump_elec": [[to_epoch_utc(self.clock.now_utc()) - 300, 1500.0]]}).encode()
            raise make_http_error(404, url)

        code, out, err = self._run(["poll", "--source", "heatpump", "--workers", "1"], http=FakeHttpClient(handler=handler))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["results"][0]["succeeded_items"], 1)

        code, out, err = self._run(["reconcile", "--nz-days-back", "0", "--no-refresh-catalogs", "--buffer-hours", "48"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["compacted_observations"], 1)

        code, out, err = self._run(["compact", "--older-than-hours", "0"])
        self.assertEqual(code, 0, err)
        self.assertGreaterEqual(json.loads(out)["observations_compacted"], 1)

    def test_reconcile_returns_exit_code_one_when_catalog_refresh_fails(self) -> None:
        d_rec = date(2026, 12, 3)
        rec_csv = (
            "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
            "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
            "2026-12-03,1,2026-12-03T00:00:00+13:00,RTD,OTA2201,N/A,1.2,0.0,50.0,N,N\n"
        ).encode("utf-8")
        http = FakeHttpClient({
            DEFAULT_NSP_DIR_URL: _NSP_HTML,
            f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv": b"bad,header\n1,2\n",
            dispatch_csv_url(d_rec): rec_csv,
        })
        with self.assertLogs("forecast_data.ingest", level="WARNING"):
            code, out, err = self._run(["reconcile", "--source", "nz_emi", "--nz-days-back", "1"], http=http)
        self.assertEqual(code, 1, err)
        payload = json.loads(out)
        self.assertEqual((payload["failed_catalogs"], payload["reconciled_days"], payload["failed_days"]), (1, 1, 0))

    def test_invalid_date_range_returns_exit_code_two(self) -> None:
        code, _out, err = self._run(["backfill", "--source", "nz_emi", "--start", "2026-12-05", "--end", "2026-12-01"])
        self.assertEqual(code, 2)
        self.assertTrue(err)

    def test_backup_verify_and_restore_subcommands_round_trip(self) -> None:
        ts_old = to_epoch_utc(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.data_dir / "state.sqlite") as db:
            db.upsert_observations([Observation(ts_old, "nz_emi", "OTA2201", 75.0, False, Quality.RECONCILED)])
        obj = FakeObjectStore()
        code, out, err = self._run(["backup"], object_store=obj, env={"FORECAST_BACKUP_BUCKET": "gs://cli-bucket"})
        self.assertEqual(code, 0, err)
        bkp = json.loads(out)
        self.assertEqual(bkp["file_count"], 2)

        code, out, err = self._run(["verify"], object_store=obj)
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["sqlite_ok"])

        restored_dir = self.data_dir / "restored"
        code, out, err = self._run(
            ["restore", "--bucket", "gs://cli-bucket", "--snapshot", "latest"],
            object_store=obj, data_dir=restored_dir,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["observation_rows"], 1)

    def test_backup_subprocess_error_surfaces_stderr_and_stdout_details(self) -> None:
        cases = (
            ("stderr", subprocess.CalledProcessError(1, ["gcloud", "storage", "cp"], stderr="snap-confine denied\n"), "snap-confine denied"),
            ("stdout", subprocess.CalledProcessError(1, ["gcloud", "storage", "cp"], output="quota exceeded\n", stderr=""), "quota exceeded"),
            ("empty", subprocess.CalledProcessError(1, ["gcloud", "storage", "cp"], output="", stderr=""), "returned non-zero exit status 1"),
        )
        for label, error, expected in cases:
            with self.subTest(case=label):
                code, _out, err = self._run(
                    ["backup", "--bucket", "gs://cli-bucket", "--no-compact"],
                    object_store=_FailingObjectStore(error),
                )
                self.assertEqual(code, 1)
                self.assertIn(expected, err)

    def test_backup_missing_bucket_and_corrupt_restore_exit_codes(self) -> None:
        code, _out, err = self._run(["backup"])
        self.assertEqual(code, 2)
        self.assertIn("bucket", err.lower())
        code, _out, err = self._run(["restore", "--bucket", "gs://empty-bucket"])
        self.assertEqual(code, 1)
        self.assertIn("No snapshots", err)

    def test_restore_with_catch_up_runs_ingest_after_swap(self) -> None:
        ts_old = to_epoch_utc(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.data_dir / "state.sqlite") as db:
            db.upsert_observations([Observation(ts_old, "nz_emi", "OTA2201", 75.0, False, Quality.RECONCILED)])
        obj = FakeObjectStore()
        self.assertEqual(self._run(["backup", "--bucket", "gs://cli-bucket"], object_store=obj)[0], 0)

        def handler(url: str, _hdrs: object) -> bytes:
            if url.endswith("/system/list/public.json"):
                return json.dumps([{"id": 5, "location": "York", "last_updated": to_epoch_utc(self.clock.now_utc())}]).encode()
            if "timeseries/data" in url:
                return json.dumps({"heatpump_elec": [[to_epoch_utc(self.clock.now_utc()) - 300, 1200.0]]}).encode()
            raise make_http_error(404, url)

        restored_dir = self.data_dir / "restored_catchup"
        code, out, err = self._run(
            ["restore", "--bucket", "gs://cli-bucket", "--catch-up", "--nz-days-back", "0", "--workers", "1"],
            http=FakeHttpClient(handler=handler), object_store=obj, data_dir=restored_dir,
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["caught_up"])

    def test_serve_subcommand_starts_real_server_and_rejects_bad_port(self) -> None:
        snap_dir = self.data_dir / "snapshots" / "active_model"
        snap_dir.mkdir(parents=True)
        (snap_dir / "latest.json").write_text('{"sectionId": "active_model", "status": "ok"}', encoding="utf-8")
        observed: dict[str, object] = {}

        def _probe_and_stop(server: ForecastHttpServer) -> None:
            port = server.server_address[1]
            analytics = server.analytics
            observed["limits"] = (analytics.store.memory_limit_mb, analytics.store.threads, analytics.max_concurrent_queries)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                observed["health"] = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=5).json()
                observed["snapshot"] = requests.get(f"http://127.0.0.1:{port}/api/snapshots/active_model", timeout=5).json()
                observed["index_status"] = requests.get(f"http://127.0.0.1:{port}/", timeout=5).status_code
            finally:
                server.shutdown()
                t.join(timeout=5.0)

        out, err = io.StringIO(), io.StringIO()
        code = main(
            ["--data-dir", str(self.data_dir), "serve", "--host", "127.0.0.1", "--port", "0"],
            clock=self.clock, stdout=out, stderr=err, serve_runner=_probe_and_stop,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(observed["limits"], (256, 2, 2))
        self.assertEqual(observed["index_status"], 200)
        self.assertEqual(observed["health"]["status"], "ok")  # type: ignore[index]
        self.assertEqual(observed["snapshot"], {"sectionId": "active_model", "status": "ok"})
        self.assertEqual(json.loads(out.getvalue())["command"], "serve")

        override: dict[str, object] = {}
        code2 = main(
            [
                "--data-dir", str(self.data_dir), "serve", "--host", "127.0.0.1", "--port", "0",
                "--memory-limit-mb", "128", "--threads", "1", "--max-concurrent-queries", "1",
            ],
            clock=self.clock, stdout=io.StringIO(), stderr=io.StringIO(),
            serve_runner=lambda s: override.update(
                limits=(s.analytics.store.memory_limit_mb, s.analytics.store.threads, s.analytics.max_concurrent_queries)
            ),
        )
        self.assertEqual(code2, 0)
        self.assertEqual(override["limits"], (128, 1, 1))

        bad_code, _out, bad_err = self._run(["serve", "--host", "127.0.0.1", "--port", "70000"])
        self.assertEqual(bad_code, 2)
        self.assertIn("port", bad_err.lower())
        bad_conc, _out, bad_conc_err = self._run(["serve", "--max-concurrent-queries", "0"])
        self.assertEqual(bad_conc, 2)
        self.assertIn("max_concurrent_queries", bad_conc_err)

    def test_custom_registry_third_source_dispatches_via_cli(self) -> None:
        ts = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        spec = SourceSpec("caiso_sim", "CAISO Sim", "UTC", date(2026, 12, 1), supports_live=True)

        class _SimSource(DataSource):
            @property
            def spec(self) -> SourceSpec:
                return spec

            def fetch_catalog(self) -> CatalogBatch:
                return CatalogBatch((Entity("caiso_sim", "S1", "Site 1"),))

            def plan_backfill(
                self,
                start_date: date,
                end_date: date,
                *,
                entity_ids: Sequence[str] | None = None,
                workers: int = 1,
                known_entities: Sequence[Entity] = (),
            ) -> BackfillPlan:
                del end_date, entity_ids, workers, known_entities
                return BackfillPlan("day", (BackfillUnit(start_date.isoformat(), start_date),))

            def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
                return SourceBatch((Observation(ts, "caiso_sim", "S1", 42.0, False, Quality.RECONCILED),))

            def fetch_live(self, ctx: PollContext) -> PollBatch:
                return PollBatch(SourceBatch((Observation(ts, "caiso_sim", "S1", 43.0, False, Quality.LIVE),)))

            def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
                return ()

            def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
                return None

        reg = default_registry()
        reg.register(spec, lambda _h, _e: _SimSource())
        code, out, err = self._run(
            ["backfill", "--source", "caiso_sim", "--start", "2026-12-01", "--end", "2026-12-01", "--system-id", "S1"],
            registry=reg,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["results"][0]["source"], "caiso_sim")

    def test_sanitize_subcommand_checks_cleans_and_supports_custom_sources(self) -> None:
        ts = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        store = DuckDbParquetStore(self.data_dir)
        store.write_observations([
            Observation(ts, "heatpump", "429", 1456.67, False, Quality.RECONCILED),
            Observation(ts + 300, "heatpump", "10", 2.0, False, Quality.RECONCILED),
            Observation(ts, "nz_emi", "ISL0661", -100.0, False, Quality.RECONCILED),
            Observation(ts, "solar_sim", "S1", 999.0, False, Quality.RECONCILED),
        ])
        with StateDb(store.state_db_path) as db:
            db.upsert_observations([Observation(ts + 600, "heatpump", "700", -500.0, False, Quality.LIVE)])

        code_fail, out_fail, err_fail = self._run(["sanitize", "--source", "heatpump", "--dry-run", "--fail-on-violations"])
        self.assertEqual(code_fail, 1, err_fail)
        res_dry = json.loads(out_fail)["results"][0]
        self.assertEqual((res_dry["parquet_rows_flagged"], res_dry["sqlite_rows_flagged"], res_dry["partitions_modified"]), (1, 1, 0))

        code_clean, out_clean, err_clean = self._run(["sanitize", "--source", "heatpump"])
        self.assertEqual(code_clean, 0, err_clean)
        self.assertEqual(json.loads(out_clean)["results"][0]["partitions_modified"], 1)

        code_ok, out_ok, err_ok = self._run(["sanitize", "--source", "all", "--dry-run", "--fail-on-violations"])
        self.assertEqual(code_ok, 0, err_ok)
        self.assertEqual(sum(r["parquet_rows_flagged"] + r["sqlite_rows_flagged"] for r in json.loads(out_ok)["results"]), 0)

        custom_spec = SourceSpec(
            "solar_sim", "Solar Sim", "UTC", date(2026, 1, 1),
            hygiene=SourceHygienePolicy(observation_cleaners=(LoadBoundsCleaner(min_load_kw=-50.0, max_load_kw=50.0),)),
        )
        reg = default_registry()
        reg.register(custom_spec, lambda _h, _e: reg.create("heatpump", _h, _e))
        code_custom, out_custom, err_custom = self._run(["sanitize", "--source", "solar_sim"], registry=reg)
        self.assertEqual(code_custom, 0, err_custom)
        self.assertEqual(json.loads(out_custom)["results"][0]["parquet_rows_flagged"], 1)

    def test_backfill_defaults_end_date_to_source_local_yesterday(self) -> None:
        self.clock = FakeClock(datetime(2026, 12, 22, 3, 35, tzinfo=timezone.utc))
        d_done = date(2026, 12, 20)
        pal_csv = (
            'Time Stamp,Time Zone,Name,PTID,Load\n'
            '"12/20/2026 00:00:00","EST","N.Y.C.",61761,5000.0\n'
        ).encode("utf-8")
        http = FakeHttpClient({pal_csv_url(d_done): pal_csv})
        code, out, err = self._run(["backfill", "--source", "nyiso", "--start", "2026-12-20"], http=http)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["results"][0]["succeeded_items"], 1)
        self.assertEqual([c.url for c in http.calls], [pal_csv_url(d_done)])

    def test_backfill_rejects_in_progress_local_end_date_and_fails_fast_for_all(self) -> None:
        self.clock = FakeClock(datetime(2026, 12, 22, 3, 35, tzinfo=timezone.utc))
        d_done = date(2026, 12, 20)
        pal_csv = (
            'Time Stamp,Time Zone,Name,PTID,Load\n'
            '"12/20/2026 00:00:00","EST","N.Y.C.",61761,5000.0\n'
        ).encode("utf-8")
        http = FakeHttpClient({pal_csv_url(d_done): pal_csv})
        bad_code, _out, bad_err = self._run(["backfill", "--source", "nyiso", "--start", "2026-12-20", "--end", "2026-12-21"], http=http)
        self.assertEqual(bad_code, 2)
        self.assertIn("2026-12-20", bad_err)
        self.assertIn("America/New_York", bad_err)
        self.assertEqual(http.calls, [])
        all_code, _out_all, all_err = self._run(["backfill", "--source", "all", "--start", "2026-12-20", "--end", "2026-12-21"], http=http)
        self.assertEqual(all_code, 2)
        self.assertIn("nyiso", all_err)
        self.assertEqual(http.calls, [])
        ok_code, _out_ok, ok_err = self._run(["backfill", "--source", "nyiso", "--start", "2026-12-20", "--end", "2026-12-20"], http=http)
        self.assertEqual(ok_code, 0, ok_err)


if __name__ == "__main__":
    unittest.main()
