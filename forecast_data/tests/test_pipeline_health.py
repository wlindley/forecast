from __future__ import annotations

import io
import json
import pathlib
import tempfile
import threading
import unittest
import urllib.request
from datetime import date, datetime, timezone

from forecast_common.testing import FakeClock
from forecast_data.analytics import AnalyticsService
from forecast_data.cli import main as cli_main
from forecast_data.models import (
    INTERVAL_SECONDS,
    BackupRecord,
    Entity,
    HierarchyEntry,
    Observation,
    Quality,
    ReconciliationAudit,
    align_5m_floor,
    to_epoch_utc,
)
from forecast_data.pipeline_health import (
    BACKUP_STALE_AFTER_SECONDS,
    BACKUP_WARN_AFTER_SECONDS,
    LIVE_STALE_AFTER_SECONDS,
    LIVE_WARN_AFTER_SECONDS,
    RECONCILED_STALE_AFTER_SECONDS,
    RECONCILED_WARN_AFTER_SECONDS,
    PipelineHealthCache,
    build_pipeline_health_snapshot,
    evaluate_lag_status,
)
from forecast_data.sources.registry import default_source_specs, live_enabled_source_ids
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore, ScopedDuckDbConnection
from forecast_data.web.app import create_server

_NOW = datetime(2026, 12, 12, 21, 0, 0, tzinfo=timezone.utc)
_NOW_UTC = to_epoch_utc(_NOW)
_SECRET_BUCKET = "gs://private-forecast-backups-secret/prod"
_SECRET_DETAIL = "Traceback: leaked_api_key=supersecret123"


class _CountingStore(DuckDbParquetStore):
    def __init__(self, data_dir: pathlib.Path) -> None:
        super().__init__(data_dir)
        self.query_opens = 0

    def open_query_connection(
        self, *, source: str | None = None, start_utc: int | None = None,
        end_utc: int | None = None, include_covariates: bool = True, include_dimensions: bool = True,
    ) -> ScopedDuckDbConnection:
        self.query_opens += 1
        return super().open_query_connection(
            source=source, start_utc=start_utc, end_utc=end_utc,
            include_covariates=include_covariates, include_dimensions=include_dimensions,
        )


def _seed_store(data_dir: pathlib.Path, *, nz_lag_s: int = 24 * 3600, backup_age_s: int = 6 * 3600) -> DuckDbParquetStore:
    store = DuckDbParquetStore(data_dir)
    anchor = align_5m_floor(_NOW_UTC)
    hp_obs = [
        Observation(anchor - i * INTERVAL_SECONDS, "heatpump", "hp1", 10.0 + (i % 5), False, Quality.LIVE)
        for i in range(1, 25)
    ]
    nz_anchor = align_5m_floor(_NOW_UTC - nz_lag_s)
    nz_obs = [
        Observation(nz_anchor - i * INTERVAL_SECONDS, "nz_emi", "OTA2201", 4000.0 + i, False, Quality.RECONCILED)
        for i in range(1, 13)
    ]
    with StateDb(store.state_db_path) as state:
        state.upsert_entities([
            Entity("heatpump", "hp1", "Site 1", first_seen_utc=anchor - 86400, last_seen_utc=anchor),
            Entity("nz_emi", "OTA2201", "Otahuhu", first_seen_utc=nz_anchor - 86400, last_seen_utc=nz_anchor),
        ])
        state.replace_entity_hierarchy(
            "nz_emi",
            [HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1), None, True)],
        )
        state.upsert_observations(hp_obs + nz_obs)
        state.record_reconciliation_audit(
            ReconciliationAudit("nz_emi", date(2026, 12, 11), _NOW_UTC - 7200, 288, 2, 15.5, 4.25)
        )
        run_ok = state.start_ingest_run("poll", "heatpump", _NOW_UTC - 600)
        state.finish_ingest_run(run_ok, _NOW_UTC - 595, "ok", 24, "clean")
        run_err = state.start_ingest_run("reconcile", "nz_emi", _NOW_UTC - 1200)
        state.finish_ingest_run(run_err, _NOW_UTC - 1180, "error", 0, _SECRET_DETAIL)
        state.record_backup(
            BackupRecord(
                "20261212T150000Z", _NOW_UTC - backup_age_s, _SECRET_BUCKET,
                14, 12_345_678, "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            )
        )
    return store


class PipelineHealthUnitTest(unittest.TestCase):
    def test_evaluate_lag_status_boundaries(self) -> None:
        self.assertEqual(evaluate_lag_status(None, 3600, 21600), "pending")
        self.assertEqual(evaluate_lag_status(0, 3600, 21600), "ok")
        self.assertEqual(evaluate_lag_status(3600, 3600, 21600), "ok")
        self.assertEqual(evaluate_lag_status(3601, 3600, 21600), "warn")
        self.assertEqual(evaluate_lag_status(21600, 3600, 21600), "warn")
        self.assertEqual(evaluate_lag_status(21601, 3600, 21600), "stale")

    def test_live_enabled_source_ids_respects_nz_api_key(self) -> None:
        specs = default_source_specs()
        self.assertEqual(live_enabled_source_ids(specs, {}), frozenset({"heatpump"}))
        self.assertEqual(live_enabled_source_ids(specs, {"NZ_EMI_API_KEY": "  "}), frozenset({"heatpump"}))
        self.assertEqual(live_enabled_source_ids(specs, {"NZ_EMI_API_KEY": "tok"}), frozenset({"heatpump", "nz_emi"}))
        partial = {"ERCOT_API_USERNAME": "u"}
        self.assertEqual(live_enabled_source_ids(specs, partial), frozenset({"heatpump"}))
        full = {
            "ERCOT_API_USERNAME": "u",
            "ERCOT_API_PASSWORD": "p",
            "ERCOT_ESR_API_SUBSCRIPTION_KEY": "k",
        }
        self.assertEqual(live_enabled_source_ids(specs, full), frozenset({"heatpump", "ercot"}))

    def test_empty_store_returns_pending_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DuckDbParquetStore(pathlib.Path(tmp))
            analytics = AnalyticsService(store, FakeClock(_NOW), default_source_specs())
            snap = build_pipeline_health_snapshot(analytics, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(snap["sectionId"], "pipeline_health")
            self.assertEqual(snap["status"], "pending")
            self.assertEqual(snap["history"], [])
            self.assertEqual(snap["payload"]["backups"]["healthStatus"], "pending")
            self.assertIsNone(snap["payload"]["backups"]["latest"])

    def test_populated_snapshot_slas_completeness_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _seed_store(pathlib.Path(tmp), nz_lag_s=24 * 3600, backup_age_s=6 * 3600)
            analytics = AnalyticsService(store, FakeClock(_NOW), default_source_specs())
            snap = build_pipeline_health_snapshot(analytics, live_enabled_sources=frozenset({"heatpump"}), history_days=7)
            self.assertEqual(snap["status"], "ok")
            self.assertEqual(len(snap["history"]), 1)
            by_src = {s["sourceId"]: s for s in snap["payload"]["sources"]}
            self.assertEqual(by_src["heatpump"]["mode"], "live")
            self.assertEqual(by_src["heatpump"]["healthStatus"], "ok")
            self.assertEqual(by_src["heatpump"]["warnAfterSeconds"], LIVE_WARN_AFTER_SECONDS)
            self.assertEqual(by_src["heatpump"]["staleAfterSeconds"], LIVE_STALE_AFTER_SECONDS)
            self.assertEqual(by_src["heatpump"]["completeness"]["24h"]["validSlots"], 24)
            self.assertEqual(by_src["nz_emi"]["mode"], "reconciled_only")
            self.assertEqual(by_src["nz_emi"]["healthStatus"], "ok")
            self.assertEqual(by_src["nz_emi"]["warnAfterSeconds"], RECONCILED_WARN_AFTER_SECONDS)
            self.assertEqual(by_src["nz_emi"]["staleAfterSeconds"], RECONCILED_STALE_AFTER_SECONDS)
            self.assertEqual(by_src["ercot"]["mode"], "reconciled_only")
            self.assertEqual(by_src["ercot"]["healthStatus"], "pending")
            self.assertIn("2/2 active sources healthy (ercot pending)", snap["summary"])
            self.assertEqual(len(snap["payload"]["dailyCompleteness30d"]), len(default_source_specs()))
            self.assertEqual(snap["payload"]["reconciliation"]["sources"][0]["sourceId"], "nz_emi")
            self.assertEqual(snap["payload"]["ingestRuns"]["summary24h"], {"total": 2, "ok": 1, "error": 1, "running": 0})
            self.assertEqual(snap["payload"]["backups"]["latest"]["manifestSha256Prefix"], "abcdef012345")
            serialized = json.dumps(snap)
            self.assertNotIn(_SECRET_BUCKET, serialized)
            self.assertNotIn(_SECRET_DETAIL, serialized)
            self.assertNotIn("bucket_uri", serialized)
            self.assertNotIn("bucketUri", serialized)

    def test_pending_source_summary_distinguishes_pending_from_unhealthy(self) -> None:
        from forecast_data.models import HierarchyLevel, SourceSpec
        with tempfile.TemporaryDirectory() as tmp:
            store = _seed_store(pathlib.Path(tmp), nz_lag_s=24 * 3600, backup_age_s=6 * 3600)
            ercot_sim = SourceSpec(
                "ercot_sim", "ERCOT Sim", "UTC", date(2025, 5, 29),
                hierarchy_levels=(HierarchyLevel("total", "Total", default_key="ERCOT"),),
                supports_live=True,
            )
            analytics = AnalyticsService(store, FakeClock(_NOW), (*default_source_specs(), ercot_sim))
            snap = build_pipeline_health_snapshot(analytics, live_enabled_sources=frozenset({"heatpump"}), history_days=7)
            self.assertEqual(snap["status"], "ok")
            self.assertIn("2/2 active sources healthy (ercot, ercot_sim pending)", snap["summary"])

    def test_snapshot_uses_single_query_pass_per_source_and_cache_invalidates_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            _seed_store(data_dir)
            store = _CountingStore(data_dir)
            clock = FakeClock(_NOW)
            analytics = AnalyticsService(store, clock, default_source_specs())
            cache = PipelineHealthCache()
            n_src = len(default_source_specs())

            first = cache.get_or_build(analytics, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(store.query_opens, n_src)
            second = cache.get_or_build(analytics, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(store.query_opens, n_src)
            self.assertEqual(first, second)

            clock.advance(INTERVAL_SECONDS)
            cache.get_or_build(analytics, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(store.query_opens, n_src * 2)

            with StateDb(store.state_db_path) as state:
                state.upsert_observations([
                    Observation(align_5m_floor(_NOW_UTC), "heatpump", "hp1", 15.0, False, Quality.LIVE),
                ])
            cache.get_or_build(analytics, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(store.query_opens, n_src * 3)

    def test_stale_live_source_and_stale_backup_mark_snapshot_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _seed_store(pathlib.Path(tmp), nz_lag_s=24 * 3600, backup_age_s=BACKUP_WARN_AFTER_SECONDS + 60)
            analytics = AnalyticsService(store, FakeClock(_NOW), default_source_specs())
            snap_live = build_pipeline_health_snapshot(analytics, live_enabled_sources=frozenset({"heatpump", "nz_emi"}))
            by_src = {s["sourceId"]: s for s in snap_live["payload"]["sources"]}
            self.assertEqual(by_src["nz_emi"]["healthStatus"], "stale")
            self.assertEqual(snap_live["payload"]["backups"]["healthStatus"], "warn")
            self.assertEqual(snap_live["status"], "stale")

        with tempfile.TemporaryDirectory() as tmp2:
            store2 = _seed_store(pathlib.Path(tmp2), nz_lag_s=24 * 3600, backup_age_s=BACKUP_STALE_AFTER_SECONDS + 60)
            analytics2 = AnalyticsService(store2, FakeClock(_NOW), default_source_specs())
            snap_bk = build_pipeline_health_snapshot(analytics2, live_enabled_sources=frozenset({"heatpump"}))
            self.assertEqual(snap_bk["payload"]["backups"]["healthStatus"], "stale")
            self.assertEqual(snap_bk["status"], "stale")


class PipelineHealthWebAndCliTest(unittest.TestCase):
    def test_web_serves_dynamic_pipeline_health_caches_and_respects_static_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            _seed_store(data_dir)
            store = _CountingStore(data_dir)
            analytics = AnalyticsService(store, FakeClock(_NOW), default_source_specs())
            snaps_dir = data_dir / "snapshots"
            server = create_server(
                analytics, host="127.0.0.1", port=0, snapshots_dir=snaps_dir,
                live_enabled_sources=frozenset({"heatpump"}), quiet=True,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshots/pipeline_health") as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["sectionId"], "pipeline_health")
                self.assertEqual(body["status"], "ok")
                self.assertEqual(store.query_opens, len(default_source_specs()))
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshots/pipeline_health") as resp_cached:
                    self.assertEqual(json.loads(resp_cached.read().decode("utf-8")), body)
                self.assertEqual(store.query_opens, len(default_source_specs()))
                override_path = snaps_dir / "pipeline_health" / "latest.json"
                override_path.parent.mkdir(parents=True, exist_ok=True)
                override_path.write_text(json.dumps({"sectionId": "pipeline_health", "override": True}), encoding="utf-8")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshots/pipeline_health") as resp2:
                    body2 = json.loads(resp2.read().decode("utf-8"))
                self.assertTrue(body2["override"])
            finally:
                server.shutdown()
                server.server_close()

    def test_cli_snapshot_health_writes_file_and_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp) / "data"
            out_file = pathlib.Path(tmp) / "pipeline_health.json"
            _seed_store(data_dir)
            stdout, stderr = io.StringIO(), io.StringIO()
            rc = cli_main(
                ["--data-dir", str(data_dir), "snapshot-health", "--out", str(out_file), "--history-days", "7"],
                clock=FakeClock(_NOW), env={}, stdout=stdout, stderr=stderr,
            )
            self.assertEqual(rc, 0, stderr.getvalue())
            from_stdout = json.loads(stdout.getvalue())
            from_file = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(from_stdout, from_file)
            self.assertEqual(from_file["sectionId"], "pipeline_health")
            self.assertEqual(from_file["status"], "ok")


if __name__ == "__main__":
    unittest.main()
