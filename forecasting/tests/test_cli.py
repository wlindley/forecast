from __future__ import annotations

import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS, ObjectStore
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import ContextLoader
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.boundaries import CandidateRecord, CandidateRegistry, CandidateSeriesScore
from forecasting.candidate_store import GcsCandidateRegistryStore
from forecasting.canonical import CANONICAL_BENCHMARK_TARGETS, CANONICAL_HORIZON_SECONDS
from forecasting.cli import main
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import ArtifactProvenance, HistoryPoint, SeriesRef
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeObjectStore
from status_page.models import SectionSnapshot, SectionStatus

_PT = ZoneInfo("America/Los_Angeles")
_SAT1 = int(datetime(2026, 11, 7, 0, 0, tzinfo=_PT).timestamp())
_SAT2 = int(datetime(2026, 11, 14, 0, 0, tzinfo=_PT).timestamp())
_SUN_1700 = int(datetime(2026, 11, 8, 17, 0, tzinfo=_PT).timestamp())
_MON1 = int(datetime(2026, 11, 9, 12, 0, tzinfo=_PT).timestamp())
_AS_OF = int(datetime(2026, 11, 8, 12, 0, tzinfo=_PT).timestamp())
_HP = SeriesRef("heatpump", "fleet_total")
_NZ = SeriesRef("nz_emi", "total", key="NZ")


def _seeded_loader(end_utc: int, hours: int = 36) -> InMemoryContextLoader:
    steps = (hours * 3600) // INTERVAL_SECONDS + 1
    start = end_utc - (steps - 1) * INTERVAL_SECONDS
    hp_pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, 600.0 + (i % 10), 700) for i in range(steps))
    nz_pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, 4200.0 + (i % 7) * 5.0, 172) for i in range(steps))
    reg_pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, 85.0 + (i % 5) * 2.0, 4) for i in range(steps))
    items = [
        InMemorySeriesData(
            t.series,
            "UTC" if t.series.source == "heatpump" else "Pacific/Auckland",
            hp_pts if t.series == _HP else (nz_pts if t.series == _NZ else reg_pts),
        )
        for t in CANONICAL_BENCHMARK_TARGETS
    ]
    return InMemoryContextLoader(items)


class ForecastingCliTest(unittest.TestCase):
    def _invoke(
        self, argv: list[str], *, clock: FakeClock, loader: ContextLoader | None = None,
        artifact_store: InMemoryForecasterStore | None = None, object_store: ObjectStore | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = main(
            argv, clock=clock, context_loader=loader, artifact_store=artifact_store,
            object_store=object_store, env=env or {}, stdout=out, stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_status_run_bootstrap_backfill_and_snapshot_lifecycle(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            code, out, err = self._invoke(["status", "--data-dir", str(data_dir), "--json"], clock=clock)
            self.assertEqual((code, err), (0, ""))
            st = json.loads(out)
            self.assertIsNone(st["activeForecaster"])
            self.assertEqual(st["timeline"], [])

            code, out, _ = self._invoke(["--data-dir", str(data_dir), "status"], clock=clock)
            self.assertEqual(code, 0)
            self.assertIn("Active forecaster: none", out)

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
            trace_paths = [s["tracePath"] for s in parsed.payload["series"]]
            self.assertTrue(all(p.startswith("data/traces/active_model_1h--") for p in trace_paths))
            for p in trace_paths:
                self.assertTrue((data_dir / "snapshots" / "traces" / p.split("/")[-1]).is_file())

            code, out, _ = self._invoke(
                ["run", "--data-dir", str(data_dir), "--bootstrap-days", "1", "--lookback-minutes", "30"],
                clock=clock, loader=loader,
            )
            self.assertEqual(code, 0)
            res2 = json.loads(out)
            self.assertIsNone(res2["issue"]["bootstrapped"])
            self.assertEqual(res2["issue"]["newlyIssued"], 0)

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
            raw_snap = snap_path.read_text(encoding="utf-8")
            self.assertNotIn("\n  ", raw_snap)

    def test_run_issues_due_forecasts_without_full_backfill_when_series_missing(self) -> None:
        from forecasting.boundaries import ActiveForecasterEntry, IssuedForecastRecord
        from forecasting.forecast_log import SqliteForecastLogStore
        from forecasting.schedule_store import SqliteForecasterScheduleStore

        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            with SqliteForecasterScheduleStore(db_path) as sched, SqliteForecastLogStore(db_path) as flog:
                sched.append(ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1"))
                flog.record_many([
                    IssuedForecastRecord(
                        _HP.canonical_id, _AS_OF, CANONICAL_HORIZON_SECONDS, 0.999,
                        "persistence@1", "persistence", "1", 600.0, _AS_OF, False,
                    ),
                ])
            code, out, err = self._invoke(
                ["run", "--data-dir", tmp, "--horizon", "1h", "--bootstrap-days", "30", "--lookback-minutes", "15"],
                clock=clock, loader=loader,
            )
            self.assertEqual((code, err), (0, ""))
            res = json.loads(out)
            self.assertEqual(res["issue"]["newlyIssued"], 4 * len(CANONICAL_BENCHMARK_TARGETS) - 1)
            with SqliteForecastLogStore(db_path) as flog:
                for target in CANONICAL_BENCHMARK_TARGETS:
                    self.assertEqual(flog.latest_origin_utc(target.series_id, horizon_seconds=CANONICAL_HORIZON_SECONDS), _AS_OF)

    def test_run_reuses_batched_context_between_issue_and_snapshot(self) -> None:
        from forecasting.boundaries import ActiveForecasterEntry
        from forecasting.schedule_store import SqliteForecasterScheduleStore
        from forecasting.tests.test_runner import CountingContextLoader

        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        counter = CountingContextLoader(_seeded_loader(_AS_OF, hours=48))
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            with SqliteForecasterScheduleStore(db_path) as sched:
                sched.append(ActiveForecasterEntry(_SAT1, "mstl_remainder@1", "mstl_remainder", "1"))
            code, _, err = self._invoke(
                ["run", "--data-dir", tmp, "--horizon", "1h", "--bootstrap-days", "30", "--lookback-minutes", "5"],
                clock=clock, loader=counter,
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(counter.load_contexts_batch_calls, 1)

    def test_switch_validation_backfill_and_env_data_dir(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SAT1, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            env = {"FORECAST_DATA_DIR": tmp}
            mon_iso = datetime.fromtimestamp(_MON1, tz=_PT).isoformat()
            code, _, err = self._invoke(["switch", "--model", "persistence", "--effective-from", mon_iso], clock=clock, env=env)
            self.assertEqual(code, 1)
            self.assertIn("Saturday or Sunday", err)

            for bad_json in ("[]", "{bad"):
                code, _, err = self._invoke(
                    ["switch", "--model", "persistence", "--effective-from", "now", "--params-json", bad_json], clock=clock, env=env
                )
                self.assertEqual(code, 1)
                self.assertIn("--params-json", err)

            code, out, err = self._invoke(
                ["switch", "--model", "persistence", "--version", "1", "--effective-from", "now", "--reason", "Initial"],
                clock=clock, env=env,
            )
            self.assertEqual((code, err), (0, ""))
            sw = json.loads(out)
            self.assertEqual(sw["entry"]["forecaster_id"], "persistence@1")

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

            code, out, _ = self._invoke(["status"], clock=clock, env=env)
            self.assertEqual(code, 0)
            self.assertIn("persistence@1", out)
            self.assertIn("Timeline entries: 2", out)

    def test_switch_artifact_id_unaligned_error_and_run_without_bootstrap(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SAT1, tz=timezone.utc))
        loader = _seeded_loader(_SAT1, hours=4)
        reg = default_registry()
        art_store = InMemoryForecasterStore(reg)
        art_store.save(PersistenceForecaster(), ArtifactProvenance("art-1", (_HP,), _SAT1, CANONICAL_HORIZON_SECONDS, 0.999, _SAT1))
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._invoke(
                ["run", "--data-dir", tmp, "--bootstrap-days", "0", "--lookback-minutes", "15"], clock=clock, loader=loader
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["snapshotStatus"], "pending")
            unaligned = datetime.fromtimestamp(_SAT1 + 17, tz=_PT).isoformat()
            code, _, err = self._invoke(["switch", "--data-dir", tmp, "--model", "persistence", "--effective-from", unaligned], clock=clock)
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith("error:"))
            code, out, err = self._invoke(
                ["switch", "--data-dir", tmp, "--model", "persistence", "--artifact-id", "art-1", "--effective-from", "now"],
                clock=clock, artifact_store=art_store,
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["entry"]["artifact_id"], "art-1")

    def test_promote_cli_env_fallback_dry_run_flags_and_fail_closed(self) -> None:
        obj = FakeObjectStore()
        GcsCandidateRegistryStore(obj, "gs://my-backup-bucket/backtest-artifacts").save(
            CandidateRegistry(
                updated_at_utc=_SUN_1700 - 300,
                candidates=(
                    CandidateRecord(
                        forecaster_id="seasonal_quantile@1", model_name="seasonal_quantile", model_version="1",
                        params=(), artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600,
                        target_quantile=0.999, run_id="wk-1", run_mode="verify", spec_sha256="d" * 64,
                        subset_start_utc=_SAT1 - 86_400, subset_end_utc=_SAT1, evaluated_at_utc=_SUN_1700 - 300,
                        series_scores=(
                            CandidateSeriesScore("heatpump/fleet_total", 4032, 4032, 0.15, 0.5),
                            CandidateSeriesScore("nz_emi/total/NZ", 4032, 4032, 0.10, 0.5),
                        ),
                    ),
                ),
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            env = {"FORECAST_DATA_DIR": tmp, "FORECAST_BACKUP_BUCKET": "gs://my-backup-bucket"}
            code, _, err = self._invoke(
                ["promote", "--data-dir", tmp], clock=FakeClock(datetime.fromtimestamp(_SUN_1700, tz=timezone.utc)), object_store=obj
            )
            self.assertEqual(code, 1)
            self.assertIn("bucket", err.lower())

            mon_clock = FakeClock(datetime.fromtimestamp(_MON1, tz=timezone.utc))
            code, out, err = self._invoke(["promote", "--dry-run", "--json"], clock=mon_clock, object_store=obj, env=env)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["outcome"], "dry_run_would_promote")
            code, _, err = self._invoke(["promote"], clock=mon_clock, object_store=obj, env=env)
            self.assertEqual(code, 1)
            self.assertIn("Saturday or Sunday", err)

            sun_clock = FakeClock(datetime.fromtimestamp(_SUN_1700 + 10, tz=timezone.utc))
            code, out, err = self._invoke(
                ["promote", "--min-improvement-pct", "1.0", "--max-abstention-pct", "5.0", "--max-age-days", "0"],
                clock=sun_clock, object_store=obj, env=env,
            )
            self.assertEqual((code, err), (0, ""))
            res = json.loads(out)
            self.assertEqual(res["outcome"], "promoted")
            self.assertEqual(res["promotedEntry"]["model_name"], "seasonal_quantile")
            self.assertEqual(res["effectiveFromUtc"], _SUN_1700 + INTERVAL_SECONDS)

            code, out, err = self._invoke(
                ["promote", "--artifact-bucket", "gs://my-backup-bucket/backtest-artifacts"],
                clock=sun_clock, object_store=obj, env={"FORECAST_DATA_DIR": tmp},
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["outcome"], "already_active")

            code, out, err = self._invoke(
                ["promote", "--dry-run"],
                clock=sun_clock, object_store=obj,
                env={"FORECAST_DATA_DIR": tmp, "FORECAST_ARTIFACT_BUCKET": "gs://my-backup-bucket/backtest-artifacts"},
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["outcome"], "already_active")
            code, _, err = self._invoke(["promote", "--max-age-days", "-1"], clock=sun_clock, object_store=obj, env=env)
            self.assertEqual(code, 1)
            self.assertIn("--max-age-days", err)

            short_obj = FakeObjectStore()
            GcsCandidateRegistryStore(short_obj, "gs://my-backup-bucket/backtest-artifacts").save(
                CandidateRegistry(
                    updated_at_utc=_SUN_1700 - 300,
                    candidates=(
                        CandidateRecord(
                            forecaster_id="seasonal_quantile@1", model_name="seasonal_quantile", model_version="1",
                            params=(), artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600,
                            target_quantile=0.999, run_id="wk-short", run_mode="verify", spec_sha256="e" * 64,
                            subset_start_utc=_SAT1 - 86_400, subset_end_utc=_SAT1, evaluated_at_utc=_SUN_1700 - 300,
                            series_scores=(
                                CandidateSeriesScore("heatpump/fleet_total", 288, 288, 0.15, 0.5),
                                CandidateSeriesScore("nz_emi/total/NZ", 288, 288, 0.10, 0.5),
                            ),
                        ),
                    ),
                )
            )
            code, out, err = self._invoke(["promote", "--dry-run", "--json"], clock=sun_clock, object_store=short_obj, env=env)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["outcome"], "no_eligible_candidates")

            obj.objects["gs://my-backup-bucket/backtest-artifacts/candidates.json"] = b"{bad"
            code, _, err = self._invoke(["promote", "--dry-run"], clock=sun_clock, object_store=obj, env=env)
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith("error:"))

            failing_obj = FakeObjectStore(
                fail_ls=subprocess.CalledProcessError(1, ["gcloud", "storage", "ls"], stderr="snap-confine denied\n"),
            )
            code, _, err = self._invoke(["promote", "--dry-run"], clock=sun_clock, object_store=failing_obj, env=env)
            self.assertEqual(code, 1)
            self.assertIn("snap-confine denied", err)

    def test_migrate_subcommand_v1_to_v2_and_idempotent(self) -> None:
        from forecasting.tests.test_sqlite_schema import _create_v1_db

        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            _create_v1_db(data_dir / "forecasting.sqlite")
            code, out, err = self._invoke(["migrate", "--data-dir", tmp, "--json"], clock=clock)
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual((payload["fromVersion"], payload["toVersion"]), (1, 2))
            self.assertFalse(payload["alreadyCurrent"])
            self.assertTrue((data_dir / "forecasting.sqlite.v1.bak").is_file())

            code2, out2, err2 = self._invoke(["migrate", "--data-dir", tmp], clock=clock)
            self.assertEqual((code2, err2), (0, ""))
            self.assertIn("already v2", out2)

    def test_multi_horizon_cli_commands_and_v1_skip(self) -> None:
        from forecasting.tests.test_sqlite_schema import _create_v1_db

        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        loader = _seeded_loader(_AS_OF, hours=48)
        with tempfile.TemporaryDirectory() as tmp:
            sat1_iso = datetime.fromtimestamp(_SAT1, tz=_PT).isoformat()
            code, out, err = self._invoke(
                ["switch", "--data-dir", tmp, "--horizon", "1w", "--model", "seasonal_quantile", "--effective-from", sat1_iso],
                clock=clock,
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["horizonSeconds"], 604800)

            code_bad, _, err_bad = self._invoke(
                ["switch", "--data-dir", tmp, "--horizon", "1m", "--model", "diurnal_ratio", "--effective-from", sat1_iso],
                clock=clock,
            )
            self.assertEqual(code_bad, 1)
            self.assertIn("cannot predict", err_bad)

            code, out, err = self._invoke(
                ["backfill", "--data-dir", tmp, "--horizon", "1w", "--days", "1"], clock=clock, loader=loader
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["horizonSeconds"], 604800)

            code, out, _ = self._invoke(["status", "--data-dir", tmp, "--json"], clock=clock)
            st = json.loads(out)
            self.assertEqual(st["horizons"]["1w"]["activeForecaster"]["forecaster_id"], "seasonal_quantile@1")
            self.assertIsNone(st["horizons"]["1h"]["activeForecaster"])

            code, out, _ = self._invoke(["snapshot", "--data-dir", tmp, "--horizon", "1w", "--days", "1"], clock=clock, loader=loader)
            snap = json.loads(out)
            self.assertEqual(snap["payload"]["horizonSeconds"], 604800)
            self.assertEqual(snap["payload"]["activeForecaster"]["forecasterId"], "seasonal_quantile@1")

            v1_dir = pathlib.Path(tmp) / "v1"
            v1_dir.mkdir()
            _create_v1_db(v1_dir / "forecasting.sqlite")
            code, out, err = self._invoke(
                ["run", "--data-dir", str(v1_dir), "--bootstrap-days", "0", "--lookback-minutes", "15"],
                clock=clock, loader=loader,
            )
            self.assertEqual((code, err), (0, ""))
            v1_run = json.loads(out)
            self.assertEqual(v1_run["horizons"]["1w"]["skipped"], "schema_v1")
            self.assertEqual(v1_run["horizons"]["1m"]["skipped"], "schema_v1")

    def test_isolated_subprocess_run_executes_all_horizons(self) -> None:
        import sys
        from forecasting._horizon_cli import _read_child_result

        with tempfile.TemporaryDirectory() as tmp:
            res_file = pathlib.Path(tmp) / "child.json"
            res_file.write_text('{"command": "run", "horizonSeconds": 3600}\n', encoding="utf-8")
            parsed, ok = _read_child_result(res_file, '0\n[noisy library log]\n{"command": "run"}\n', 3600)
            self.assertTrue(ok)
            self.assertEqual(parsed["horizonSeconds"], 3600)

            proc = subprocess.run(
                [sys.executable, "-m", "forecasting.cli", "run", "--data-dir", tmp, "--bootstrap-days", "0", "--lookback-minutes", "15"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["command"], "run")
            self.assertEqual(set(payload["horizons"].keys()), {"1h", "1w", "1m"})
            self.assertEqual(payload["horizons"]["1w"]["horizonSeconds"], 604800)
            self.assertEqual(payload["horizons"]["1m"]["horizonSeconds"], 2592000)


if __name__ == "__main__":
    unittest.main()
