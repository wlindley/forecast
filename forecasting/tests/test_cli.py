"""End-to-end CLI boundary tests for `forecasting.cli` and `python -m forecasting`."""
from __future__ import annotations

import io
import json
import pathlib
import tempfile
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.canonical import CANONICAL_HORIZON_SECONDS
from forecasting.cli import main
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import ArtifactProvenance, HistoryPoint, SeriesRef
from forecasting.registry import default_registry
from status_page.models import SectionSnapshot, SectionStatus

_PT = ZoneInfo("America/Los_Angeles")
_SAT1 = int(datetime(2026, 11, 7, 0, 0, tzinfo=_PT).timestamp())
_SAT2 = int(datetime(2026, 11, 14, 0, 0, tzinfo=_PT).timestamp())
_MON1 = int(datetime(2026, 11, 9, 12, 0, tzinfo=_PT).timestamp())
_AS_OF = int(datetime(2026, 11, 8, 12, 0, tzinfo=_PT).timestamp())
_HP = SeriesRef("heatpump", "fleet_total")
_NZ = SeriesRef("nz_emi", "total", key="NZ")


def _seeded_loader(end_utc: int, hours: int = 36) -> InMemoryContextLoader:
    steps = (hours * 3600) // INTERVAL_SECONDS + 1
    start = end_utc - (steps - 1) * INTERVAL_SECONDS
    hp_pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, 600.0 + (i % 10), 700) for i in range(steps))
    nz_pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, 4200.0 + (i % 7) * 5.0, 172) for i in range(steps))
    return InMemoryContextLoader([InMemorySeriesData(_HP, "UTC", hp_pts), InMemorySeriesData(_NZ, "Pacific/Auckland", nz_pts)])


class ForecastingCliTest(unittest.TestCase):
    def _invoke(
        self, argv: list[str], *, clock: FakeClock, loader: InMemoryContextLoader | None = None,
        artifact_store: InMemoryForecasterStore | None = None, env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = main(
            argv, clock=clock, context_loader=loader, artifact_store=artifact_store,
            env=env or {}, stdout=out, stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_status_run_bootstrap_backfill_and_snapshot_lifecycle(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            # Initial status on empty DB (both JSON and human text, plus --data-dir before/after subcommand).
            code, out, err = self._invoke(["status", "--data-dir", str(data_dir), "--json"], clock=clock)
            self.assertEqual((code, err), (0, ""))
            st = json.loads(out)
            self.assertIsNone(st["activeForecaster"])
            self.assertEqual(st["timeline"], [])

            code, out, _ = self._invoke(["--data-dir", str(data_dir), "status"], clock=clock)
            self.assertEqual(code, 0)
            self.assertIn("Active forecaster: none", out)

            # First `run` auto-bootstraps, backfills, and writes snapshots/active_model/latest.json atomically.
            code, out, err = self._invoke(
                ["run", "--data-dir", str(data_dir), "--bootstrap-days", "1", "--lookback-minutes", "30"],
                clock=clock, loader=loader,
            )
            self.assertEqual((code, err), (0, ""))
            res = json.loads(out)
            self.assertEqual(res["command"], "run")
            self.assertIsNotNone(res["issue"]["bootstrapped"])
            self.assertGreater(res["issue"]["newlyIssued"], 0)
            snap_path = data_dir / "snapshots" / "active_model" / "latest.json"
            self.assertTrue(snap_path.is_file())
            parsed = SectionSnapshot.from_dict(json.loads(snap_path.read_text(encoding="utf-8")))
            self.assertEqual(parsed.status, SectionStatus.OK)

            # Second `run` uses incremental lookback (no re-bootstrap, 0 new at same clock).
            code, out, _ = self._invoke(
                ["run", "--data-dir", str(data_dir), "--bootstrap-days", "1", "--lookback-minutes", "30"],
                clock=clock, loader=loader,
            )
            self.assertEqual(code, 0)
            res2 = json.loads(out)
            self.assertIsNone(res2["issue"]["bootstrapped"])
            self.assertEqual(res2["issue"]["newlyIssued"], 0)

            # `snapshot` writes to stdout when --out omitted, and to file when --out given.
            code, out, _ = self._invoke(["snapshot", "--data-dir", str(data_dir), "--days", "1"], clock=clock, loader=loader)
            self.assertEqual(code, 0)
            self.assertEqual(SectionSnapshot.from_dict(json.loads(out)).section_id, "active_model")

            custom_out = data_dir / "custom.json"
            code, out, _ = self._invoke(
                ["snapshot", "--data-dir", str(data_dir), "--days", "1", "--out", str(custom_out)],
                clock=clock, loader=loader,
            )
            self.assertEqual(code, 0)
            self.assertTrue(custom_out.is_file())

    def test_switch_validation_backfill_and_env_data_dir(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SAT1, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            env = {"FORECAST_DATA_DIR": tmp}
            # Reject weekday timestamp.
            mon_iso = datetime.fromtimestamp(_MON1, tz=_PT).isoformat()
            code, _, err = self._invoke(["switch", "--model", "persistence", "--effective-from", mon_iso], clock=clock, env=env)
            self.assertEqual(code, 1)
            self.assertIn("Saturday or Sunday", err)

            # Reject bad JSON params and malformed JSON syntax.
            for bad_json in ("[]", "{bad"):
                code, _, err = self._invoke(
                    ["switch", "--model", "persistence", "--effective-from", "now", "--params-json", bad_json], clock=clock, env=env
                )
                self.assertEqual(code, 1)
                self.assertIn("--params-json", err)

            # Valid switch at `now` (Saturday) with explicit --version succeeds.
            code, out, err = self._invoke(
                ["switch", "--model", "persistence", "--version", "1", "--effective-from", "now", "--reason", "Initial"],
                clock=clock, env=env,
            )
            self.assertEqual((code, err), (0, ""))
            sw = json.loads(out)
            self.assertEqual(sw["entry"]["forecaster_id"], "persistence@1")

            # Backfill at _AS_OF, then verify backdating is rejected while future Saturday pre-schedule succeeds.
            clock.set(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
            code, out, err = self._invoke(["backfill", "--days", "1"], clock=clock, loader=loader, env=env)
            self.assertEqual((code, err), (0, ""))
            self.assertGreater(json.loads(out)["result"]["newlyIssued"], 0)

            sat2_iso = datetime.fromtimestamp(_SAT2, tz=_PT).isoformat()
            code, out, err = self._invoke(
                ["switch", "--model", "persistence", "--forecaster-id", "persistence@1b",
                 "--params-json", '{"max_staleness_seconds": 1800}', "--effective-from", sat2_iso, "--reason", "Tune"],
                clock=clock, env=env,
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["entry"]["forecaster_id"], "persistence@1b")

            # Human status shows active entry and 2 timeline entries.
            code, out, _ = self._invoke(["status"], clock=clock, env=env)
            self.assertEqual(code, 0)
            self.assertIn("persistence@1", out)
            self.assertIn("Timeline entries: 2", out)

    def test_switch_artifact_id_unaligned_error_and_run_without_bootstrap(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SAT1, tz=timezone.utc))
        loader = _seeded_loader(_SAT1, hours=4)
        reg = default_registry()
        art_store = InMemoryForecasterStore(reg)
        art_store.save(PersistenceForecaster(), ArtifactProvenance("art-1", _HP, _SAT1, CANONICAL_HORIZON_SECONDS, 0.999, _SAT1))
        with tempfile.TemporaryDirectory() as tmp:
            # run --bootstrap-days 0 emits a pending snapshot without bootstrapping.
            code, out, err = self._invoke(
                ["run", "--data-dir", tmp, "--bootstrap-days", "0", "--lookback-minutes", "15"], clock=clock, loader=loader
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["snapshotStatus"], "pending")
            # Unaligned --effective-from rejected.
            unaligned = datetime.fromtimestamp(_SAT1 + 17, tz=_PT).isoformat()
            code, _, err = self._invoke(["switch", "--data-dir", tmp, "--model", "persistence", "--effective-from", unaligned], clock=clock)
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith("error:"))
            # Artifact-backed switch infers version from artifact manifest.
            code, out, err = self._invoke(
                ["switch", "--data-dir", tmp, "--model", "persistence", "--artifact-id", "art-1", "--effective-from", "now"],
                clock=clock, artifact_store=art_store,
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["entry"]["artifact_id"], "art-1")


if __name__ == "__main__":
    unittest.main()
