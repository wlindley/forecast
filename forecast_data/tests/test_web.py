"""Boundary tests for `forecast_data.web.app` against a real loopback HTTP server."""
from __future__ import annotations

import pathlib
import tempfile
import threading
import unittest
from datetime import date, datetime, timezone

import requests

from forecast_data.analytics import AnalyticsService
from forecast_data.models import (
    Entity, Island, NzCovariate, NzHierarchyRow,
    Observation, Quality, ReconciliationType, Source, to_epoch_utc,
)
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeClock
from forecast_data.web.app import create_server

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


class WebAppTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.store = DuckDbParquetStore(self.root / "data")
        self.static_dir = self.root / "static"
        self.static_dir.mkdir()
        (self.static_dir / "index.html").write_text("<!doctype html><title>Explorer</title>", encoding="utf-8")
        (self.static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
        (self.root / "secret.txt").write_text("nope", encoding="utf-8")
        self._seed()
        self.clock = FakeClock(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc))
        self.server = create_server(
            AnalyticsService(self.store, self.clock),
            host="127.0.0.1", port=0, static_dir=self.static_dir, quiet=True,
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
            db.replace_nz_hierarchy([
                NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 1, 1)),
                NzHierarchyRow("ISL0661", "ORON", Island.SI, "Canterbury", ReconciliationType.GN, date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity(Source.NZ_EMI, "OTA2201", "Otahuhu", (("island", "NI"),), T0, T0 + 600),
                Entity(Source.NZ_EMI, "ISL0661", "Islington", (("island", "SI"),), T0, T0 + 600),
            ])
        self.store.write_observations([
            Observation(T0, Source.NZ_EMI, "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, Source.NZ_EMI, "ISL0661", 50.0, False, Quality.RECONCILED),
            Observation(T0 + 300, Source.NZ_EMI, "OTA2201", 200.0, False, Quality.RECONCILED),
            Observation(T0 + 300, Source.NZ_EMI, "ISL0661", 100.0, False, Quality.RECONCILED),
        ])
        self.store.write_nz_covariates([
            NzCovariate(T0, "OTA2201", generation_kw=12.0, price_nzd_per_mwh=60.0),
        ])

    def test_health_and_entities_endpoints(self) -> None:
        r_health = requests.get(f"{self.base_url}/api/health", timeout=5)
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_health.headers.get("Cache-Control"), "no-store")
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["sources"]["nz_emi"]["observation_count"], 4)

        r_ent = requests.get(f"{self.base_url}/api/entities", params={"source": "nz_emi"}, timeout=5)
        self.assertEqual(r_ent.status_code, 200)
        ent = r_ent.json()
        self.assertEqual(ent["islands"], ["NI", "SI"])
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
        self.assertEqual(ser["resolution"], "5m")
        self.assertEqual(sorted(s["key"] for s in ser["series"]), ["NI", "SI"])

        r_stats = requests.get(f"{self.base_url}/api/stats", params={**common, "level": "nz_total"}, timeout=5)
        self.assertEqual(r_stats.status_code, 200)
        rows = {row["window"]: row for row in r_stats.json()["rows"]}
        self.assertAlmostEqual(rows["selected"]["completeness_pct"], 100.0)
        self.assertAlmostEqual(rows["selected"]["p50_kw"], 225.0)
        self.assertAlmostEqual(rows["selected"]["peak_to_p50"], 300.0 / 225.0, places=4)

        r_prof = requests.get(f"{self.base_url}/api/profile", params={**common, "level": "nz_total", "bins": "4"}, timeout=5)
        self.assertEqual(r_prof.status_code, 200)
        prof = r_prof.json()
        self.assertEqual(prof["timezone"], "Pacific/Auckland")
        self.assertEqual(len(prof["weekday"]), 24)
        self.assertEqual(len(prof["duration_curve"]), 101)
        self.assertEqual(sum(b["count"] for b in prof["histogram"]), 2)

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
        self.assertEqual(requests.get(f"{self.base_url}/api/unknown", timeout=5).status_code, 404)
        with self.assertRaises(ValueError):
            create_server(AnalyticsService(self.store, self.clock), host="", port=0)
        with self.assertRaises(ValueError):
            create_server(AnalyticsService(self.store, self.clock), host="127.0.0.1", port=70000)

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


if __name__ == "__main__":
    unittest.main()
