from __future__ import annotations

import http.client
import pathlib
import tempfile
import threading
import unittest
from datetime import date, datetime, timezone

import requests

from forecast_data.analytics import AnalyticsService
from forecast_data.models import (
    Covariate, CovariateSpec, Entity, HierarchyEntry, HierarchyLevel,
    Observation, Quality, RollupAgg, SourceSpec, to_epoch_utc,
)
from forecast_data.sources.registry import default_source_specs
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_common.testing import FakeClock
from forecast_data.web.app import create_server

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
SYNTH_SPEC = SourceSpec(
    source_id="caiso_sim", display_name="CAISO Sim", timezone="America/Los_Angeles",
    earliest_date=date(2026, 1, 1), covariates=(CovariateSpec("solar_kw", "Solar (kW)", RollupAgg.SUM),),
    hierarchy_levels=(HierarchyLevel("total", "CAISO Total", default_key="CAISO"),),
    attribution="CAISO Test",
)


class WebAppTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.store = DuckDbParquetStore(self.root / "data")
        self.static_dir = self.root / "static"
        self.static_dir.mkdir()
        self.snapshots_dir = self.root / "snapshots"
        self.snapshots_dir.mkdir()
        (self.static_dir / "index.html").write_text("<!doctype html><title>Explorer</title>", encoding="utf-8")
        (self.static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
        (self.root / "secret.txt").write_text("nope", encoding="utf-8")
        self._seed()
        self.clock = FakeClock(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc))
        self.specs = (*default_source_specs(), SYNTH_SPEC)
        self.server = create_server(
            AnalyticsService(self.store, self.clock, self.specs),
            host="127.0.0.1", port=0, static_dir=self.static_dir,
            snapshots_dir=self.snapshots_dir, quiet=True,
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)
        self._tmp.cleanup()

    def _seed(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "island", "SI", date(2020, 1, 1)),
            ])
            db.replace_entity_hierarchy("caiso_sim", [
                HierarchyEntry("caiso_sim", "PGE_1", "total", "CAISO", date(2026, 1, 1)),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), T0, T0 + 600),
                Entity("nz_emi", "ISL0661", "Islington", (("island", "SI"),), T0, T0 + 600),
                Entity("caiso_sim", "PGE_1", "PG&E Bay", (), T0, T0 + 600),
            ])
        self.store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "ISL0661", 50.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "OTA2201", 200.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "ISL0661", 100.0, False, Quality.RECONCILED),
            Observation(T0, "caiso_sim", "PGE_1", 500.0, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(T0, "nz_emi", "OTA2201", "generation_kw", 12.0),
            Covariate(T0, "nz_emi", "OTA2201", "price_nzd_per_mwh", 60.0),
            Covariate(T0, "caiso_sim", "PGE_1", "solar_kw", 120.0),
        ])

    def test_sources_health_and_entities_endpoints(self) -> None:
        r_src = requests.get(f"{self.base_url}/api/sources", timeout=5)
        self.assertEqual(r_src.status_code, 200)
        self.assertEqual([s["source_id"] for s in r_src.json()["sources"]], ["nz_emi", "heatpump", "nyiso", "caiso_sim"])

        r_health = requests.get(f"{self.base_url}/api/health", timeout=5)
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_health.headers.get("Cache-Control"), "no-store")
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["sources"]["nz_emi"]["observation_count"], 4)
        self.assertEqual(body["sources"]["caiso_sim"]["observation_count"], 1)

        r_full = requests.get(f"{self.base_url}/api/health", params={"mode": "full"}, timeout=5)
        self.assertEqual(r_full.status_code, 200)
        self.assertEqual(r_full.json(), body)

        r_live = requests.get(f"{self.base_url}/api/health", params={"mode": "liveness"}, timeout=5)
        self.assertEqual(r_live.status_code, 200)
        self.assertEqual(r_live.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_live.headers.get("Cache-Control"), "no-store")
        self.assertEqual(r_live.json(), {"status": "ok", "now_utc": to_epoch_utc(self.clock.now_utc())})

        r_bad_mode = requests.get(f"{self.base_url}/api/health", params={"mode": "bogus"}, timeout=5)
        self.assertEqual(r_bad_mode.status_code, 400)
        self.assertIn("error", r_bad_mode.json())

        r_ent = requests.get(f"{self.base_url}/api/entities", params={"source": "nz_emi"}, timeout=5)
        self.assertEqual(r_ent.status_code, 200)
        ent = r_ent.json()
        self.assertEqual(ent["groups"]["island"], ["NI", "SI"])
        self.assertEqual(len(ent["entities"]), 2)

    def test_series_stats_and_profile_endpoints(self) -> None:
        common = {"source": "nz_emi", "start": str(T0), "end": str(T0 + 600)}
        r_ser = requests.get(
            f"{self.base_url}/api/series",
            params={**common, "level": "island", "keys": "NI,SI", "covariate": "price_nzd_per_mwh"},
            timeout=5,
        )
        self.assertEqual(r_ser.status_code, 200)
        ser = r_ser.json()
        self.assertEqual((ser["resolution"], ser["covariate_label"]), ("5m", "Price (NZD/MWh)"))
        self.assertEqual(sorted(s["key"] for s in ser["series"]), ["NI", "SI"])

        r_stats = requests.get(f"{self.base_url}/api/stats", params={**common, "level": "total"}, timeout=5)
        self.assertEqual(r_stats.status_code, 200)
        self.assertEqual([row["window"] for row in r_stats.json()["rows"]], ["24h", "7d", "selected"])
        rows = {row["window"]: row for row in r_stats.json()["rows"]}
        self.assertAlmostEqual(rows["selected"]["completeness_pct"], 100.0)
        self.assertAlmostEqual(rows["selected"]["p50_kw"], 225.0)
        self.assertAlmostEqual(rows["selected"]["peak_to_p50"], 300.0 / 225.0, places=4)

        r_all = requests.get(f"{self.base_url}/api/stats", params={**common, "level": "total", "windows": "all"}, timeout=5)
        self.assertEqual(r_all.status_code, 200)
        self.assertEqual([row["window"] for row in r_all.json()["rows"]], ["24h", "7d", "30d", "90d", "1y", "selected"])
        self.assertEqual(
            requests.get(f"{self.base_url}/api/stats", params={**common, "level": "total", "windows": "bogus"}, timeout=5).status_code,
            400,
        )

        r_prof = requests.get(f"{self.base_url}/api/profile", params={**common, "level": "total", "bins": "4"}, timeout=5)
        self.assertEqual(r_prof.status_code, 200)
        prof = r_prof.json()
        self.assertEqual((prof["timezone"], len(prof["weekday"]), len(prof["duration_curve"])), ("Pacific/Auckland", 24, 101))
        self.assertEqual(sum(b["count"] for b in prof["histogram"]), 2)

        r_caiso = requests.get(
            f"{self.base_url}/api/series",
            params={"source": "caiso_sim", "start": str(T0), "end": str(T0 + 300), "covariate": "solar_kw"},
            timeout=5,
        )
        self.assertEqual(r_caiso.status_code, 200)
        self.assertEqual(r_caiso.json()["series"][0]["points"][0]["covariate"], 120.0)

    def test_default_range_uses_latest_data_and_bad_params_return_400(self) -> None:
        r_def = requests.get(f"{self.base_url}/api/series", params={"source": "nz_emi", "range": "24h"}, timeout=5)
        self.assertEqual(r_def.status_code, 200)
        self.assertEqual(len(r_def.json()["series"][0]["points"]), 2)

        for url, params in [
            ("/api/entities", {"source": "invalid"}),
            ("/api/series", {"source": "nz_emi", "start": "not-a-date"}),
            ("/api/series", {"source": "nz_emi", "start": "-5"}),
            ("/api/series", {"source": "nz_emi", "start": str(T0 + 600), "end": str(T0)}),
            ("/api/series", {"source": "heatpump", "mode": "fixed_cohort"}),
            ("/api/stats", {"source": "nz_emi", "level": "region"}),
            ("/api/profile", {"source": "nz_emi", "bins": "0"}),
        ]:
            resp = requests.get(f"{self.base_url}{url}", params=params, timeout=5)
            self.assertEqual(resp.status_code, 400, f"expected 400 for {url} {params}: {resp.text}")
            self.assertIn("error", resp.json())

        r_iso = requests.get(
            f"{self.base_url}/api/series",
            params={"source": "nz_emi", "start": "2026-12-01T00:00:00Z", "end": "2026-12-01T00:10:00Z"},
            timeout=5,
        )
        self.assertEqual(r_iso.status_code, 200)
        self.assertEqual(len(r_iso.json()["series"][0]["points"]), 2)
        for ep in ("/api/series", "/api/stats", "/api/profile"):
            r_min = requests.get(
                f"{self.base_url}{ep}",
                params={"source": "nz_emi", "start": "2026-12-01T00:00Z", "end": "2026-12-01T00:10Z"},
                timeout=5,
            )
            self.assertEqual(r_min.status_code, 200, f"{ep} failed: {r_min.text}")
        self.assertEqual(requests.get(f"{self.base_url}/api/unknown", timeout=5).status_code, 404)
        with self.assertRaises(ValueError):
            create_server(AnalyticsService(self.store, self.clock, self.specs), host="", port=0)
        with self.assertRaises(ValueError):
            create_server(AnalyticsService(self.store, self.clock, self.specs), host="127.0.0.1", port=70000)

    def test_static_files_and_path_traversal_blocked(self) -> None:
        r_idx = requests.get(f"{self.base_url}/", timeout=5)
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("text/html", r_idx.headers.get("Content-Type", ""))
        self.assertIn("Explorer", r_idx.text)

        r_js = requests.get(f"{self.base_url}/static/app.js", timeout=5)
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("javascript", r_js.headers.get("Content-Type", ""))

        for bad_path in ("/static/../secret.txt", "/static/%2e%2e/secret.txt", "/unknown"):
            resp = requests.get(f"{self.base_url}{bad_path}", timeout=5)
            self.assertEqual(resp.status_code, 404, f"expected 404 for {bad_path}")

    def test_snapshots_endpoint_serves_valid_json_and_enforces_security_bounds(self) -> None:
        active_dir = self.snapshots_dir / "active_model"
        active_dir.mkdir()
        (active_dir / "latest.json").write_text('{"sectionId": "active_model", "status": "ok"}', encoding="utf-8")

        r_ok = requests.get(f"{self.base_url}/api/snapshots/active_model", timeout=5)
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_ok.headers.get("Cache-Control"), "no-store")
        self.assertEqual(r_ok.json(), {"sectionId": "active_model", "status": "ok"})

        self.assertEqual(requests.get(f"{self.base_url}/api/snapshots/missing_section", timeout=5).status_code, 404)

        for bad_slug in ("", "%2e%2e", "a..b", "BadSlug", "a/b", "a" * 65, "-lead-dash"):
            resp = requests.get(f"{self.base_url}/api/snapshots/{bad_slug}", timeout=5)
            self.assertEqual(resp.status_code, 400, f"expected 400 for slug {bad_slug!r}: {resp.text}")

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/api/snapshots/..")
            raw_resp = conn.getresponse()
            self.assertEqual(raw_resp.status, 400)
        finally:
            conn.close()

        esc_dir = self.snapshots_dir / "escape_sec"
        esc_dir.mkdir()
        (esc_dir / "latest.json").symlink_to(self.root / "secret.txt")
        self.assertEqual(requests.get(f"{self.base_url}/api/snapshots/escape_sec", timeout=5).status_code, 404)

        big_dir = self.snapshots_dir / "too_big"
        big_dir.mkdir()
        (big_dir / "latest.json").write_bytes(b" " * (2 * 1024 * 1024 + 16))
        r_big = requests.get(f"{self.base_url}/api/snapshots/too_big", timeout=5)
        self.assertEqual(r_big.status_code, 500)
        self.assertIn("size", r_big.json()["error"].lower())

        bad_dir = self.snapshots_dir / "corrupt_sec"
        bad_dir.mkdir()
        (bad_dir / "latest.json").write_text("{not-json", encoding="utf-8")
        r_bad = requests.get(f"{self.base_url}/api/snapshots/corrupt_sec", timeout=5)
        self.assertEqual(r_bad.status_code, 500)
        self.assertIn("corrupt", r_bad.json()["error"].lower())

        traces_dir = self.snapshots_dir / "traces"
        traces_dir.mkdir()
        raw_trace = '{ "seriesId": "heatpump/fleet_total" }\n'
        trace_file = traces_dir / "active_model_1h--hp-12345678.json"
        trace_file.write_text(raw_trace, encoding="utf-8")
        r_tr = requests.get(f"{self.base_url}/api/snapshots/traces/active_model_1h--hp-12345678.json", timeout=5)
        self.assertEqual(r_tr.status_code, 200)
        self.assertEqual(r_tr.text, raw_trace)
        r_tr2 = requests.get(f"{self.base_url}/api/snapshots/traces/active_model_1h--hp-12345678.json", timeout=5)
        self.assertEqual(r_tr2.status_code, 200)
        self.assertEqual(r_tr2.text, raw_trace)
        (traces_dir / "active_model_1h--nan-12345678.json").write_text('{"x": NaN}', encoding="utf-8")
        r_nan = requests.get(f"{self.base_url}/api/snapshots/traces/active_model_1h--nan-12345678.json", timeout=5)
        self.assertEqual(r_nan.status_code, 500)
        self.assertIn("corrupt", r_nan.json()["error"].lower())
        trace_file.write_text("{corrupt", encoding="utf-8")
        r_over = requests.get(f"{self.base_url}/api/snapshots/traces/active_model_1h--hp-12345678.json", timeout=5)
        self.assertEqual(r_over.status_code, 500)
        self.assertIn("corrupt", r_over.json()["error"].lower())
        self.assertEqual(requests.get(f"{self.base_url}/api/snapshots/traces/active_model_1h--missing-12345678.json", timeout=5).status_code, 404)
        self.assertEqual(requests.get(f"{self.base_url}/api/snapshots/traces/bad_name.json", timeout=5).status_code, 400)

    def test_unhandled_error_returns_500_json_nan_sanitized_and_explicit_window_skips_bounds(self) -> None:
        from forecast_data.analytics import LivenessSummary, NamedSeries, SeriesPoint, SeriesResponse

        class _EdgeAnalytics:
            def __init__(self, spec: SourceSpec) -> None:
                self.source_specs = (spec,)
                self.bounds_calls = 0

            def get_spec(self, source: str) -> SourceSpec:
                return self.source_specs[0]

            def get_liveness(self) -> LivenessSummary:
                return LivenessSummary(status="ok", now_utc=T0 + 600)

            def get_health(self) -> object:
                raise RuntimeError("duckdb OOM simulated")

            def get_source_bounds(self, source: str) -> tuple[int | None, int | None, int]:
                self.bounds_calls += 1
                return (T0, T0 + 300, T0 + 600)

            def get_series(self, query: object) -> SeriesResponse:
                pt = SeriesPoint(T0, float("nan"), float("-inf"), float("inf"), 1.0, float("nan"))
                return SeriesResponse("nz_emi", T0, T0 + 300, "5m", None, None, (NamedSeries("NZ", (pt,)),))

        fake = _EdgeAnalytics(default_source_specs()[0])
        srv = create_server(fake, host="127.0.0.1", port=0, static_dir=self.static_dir, quiet=True)  # type: ignore[arg-type]
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            r500 = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=5)
            self.assertEqual(r500.status_code, 500)
            self.assertIn("duckdb OOM simulated", r500.json()["error"])

            r_live = requests.get(f"http://127.0.0.1:{port}/api/health", params={"mode": "liveness"}, timeout=5)
            self.assertEqual(r_live.status_code, 200)
            self.assertEqual(r_live.json(), {"status": "ok", "now_utc": T0 + 600})

            r_bad = requests.get(f"http://127.0.0.1:{port}/api/health", params={"mode": "invalid"}, timeout=5)
            self.assertEqual(r_bad.status_code, 400)

            r_ser = requests.get(
                f"http://127.0.0.1:{port}/api/series",
                params={"source": "nz_emi", "start": str(T0), "end": str(T0 + 300)},
                timeout=5,
            )
            self.assertEqual(r_ser.status_code, 200)
            self.assertEqual(fake.bounds_calls, 0)
            pt = r_ser.json()["series"][0]["points"][0]
            self.assertEqual((pt["load_kw"], pt["min_kw"], pt["max_kw"], pt["covariate"]), (None, None, None, None))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5.0)

    def test_readiness_endpoint_reports_ok_and_503_on_corrupt_sqlite(self) -> None:
        r_ok = requests.get(f"{self.base_url}/api/health", params={"mode": "ready"}, timeout=5)
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["databases"]["state"], {"ok": True, "detail": "ok"})
        self.assertEqual(body["databases"]["forecasting"], {"ok": True, "detail": "absent"})

        fdb = self.store.data_dir / "forecasting.sqlite"
        fdb.write_bytes(b"corrupt-forecasting-db")
        r_bad_fdb = requests.get(f"{self.base_url}/api/health", params={"mode": "ready"}, timeout=5)
        self.assertEqual(r_bad_fdb.status_code, 503)
        self.assertEqual(r_bad_fdb.json()["status"], "error")
        self.assertFalse(r_bad_fdb.json()["databases"]["forecasting"]["ok"])
        self.assertTrue(r_bad_fdb.json()["databases"]["state"]["ok"])
        fdb.unlink()

        self.store.state_db_path.write_bytes(b"corrupt-state-db")
        r_bad_state = requests.get(f"{self.base_url}/api/health", params={"mode": "ready"}, timeout=5)
        self.assertEqual(r_bad_state.status_code, 503)
        self.assertEqual(r_bad_state.json()["status"], "error")
        self.assertFalse(r_bad_state.json()["databases"]["state"]["ok"])

    def test_level_summary_endpoint(self) -> None:
        common = {"source": "nz_emi", "start": str(T0), "end": str(T0 + 600)}
        r_ok = requests.get(f"{self.base_url}/api/level-summary", params={**common, "levels": "total,island,entity"}, timeout=5)
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertEqual([lvl["level"] for lvl in body["levels"]], ["total", "island", "entity"])
        self.assertTrue(body["levels"][0]["guarded"])
        self.assertFalse(body["levels"][2]["guarded"])
        self.assertEqual({r["key"] for r in body["levels"][2]["rows"]}, {"OTA2201", "ISL0661"})

        r_def = requests.get(f"{self.base_url}/api/level-summary", params={"source": "caiso_sim", "range": "24h"}, timeout=5)
        self.assertEqual(r_def.status_code, 200)
        self.assertEqual([lvl["level"] for lvl in r_def.json()["levels"]], ["total"])

        for bad_params in (
            {**common, "levels": "bogus"},
            {"source": "nz_emi", "levels": "entity", "start": str(T0), "end": str(T0 + 31 * 86400)},
            {"source": "heatpump", "levels": "fixed_cohort", "start": str(T0), "end": str(T0 + 600)},
        ):
            resp = requests.get(f"{self.base_url}/api/level-summary", params=bad_params, timeout=5)
            self.assertEqual(resp.status_code, 400, f"expected 400 for {bad_params}: {resp.text}")

        r_snap = requests.get(f"{self.base_url}/api/snapshots/data_granularity", timeout=15)
        self.assertEqual(r_snap.status_code, 200)
        self.assertEqual(r_snap.json()["sectionId"], "data_granularity")
        self.assertEqual(r_snap.json()["category"], "data")


if __name__ == "__main__":
    unittest.main()
