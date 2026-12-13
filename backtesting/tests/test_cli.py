"""Boundary and end-to-end CLI tests for `backtesting.cli` and `python3 -m backtesting`."""
from __future__ import annotations

from datetime import date, datetime, timezone
import io
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS, DuckDbParquetStore
from forecast_data.models import Entity, HierarchyEntry, Observation, Quality
from forecast_data.state import StateDb
from forecasting import (
    ArtifactProvenance,
    ForecasterRegistry,
    GcsCandidateRegistryStore,
    LocalForecasterStore,
    PersistenceForecaster,
    SeriesRef,
    default_registry,
)
from status_page.models import SectionSnapshot

from backtesting import RunLock, compute_spec_sha256, load_experiment_spec
from backtesting.cli import main
from backtesting.tests.fixtures import T0, RecordingObjectStore, build_test_registry

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SMOKE_PRESET = REPO_ROOT / "backtesting" / "presets" / "canonical_smoke.yaml"
FIXED_NOW = datetime(2025, 12, 10, 12, 0, tzinfo=timezone.utc)


def _invoke(argv: list[str], **kwargs: object) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        env=kwargs.pop("env", {}),  # type: ignore[arg-type]
        clock=kwargs.pop("clock", FakeClock(FIXED_NOW)),  # type: ignore[arg-type]
        stream=out,
        err_stream=err,
        **kwargs,  # type: ignore[arg-type]
    )
    return code, out.getvalue(), err.getvalue()


class CliInspectCommandsTest(unittest.TestCase):
    def test_validate_spec_live_canonical_smoke_preset_and_errors(self) -> None:
        spec = load_experiment_spec(SMOKE_PRESET)
        self.assertEqual(spec.name, "canonical_smoke")
        self.assertEqual([s.canonical_id for s in spec.series], ["heatpump/fleet_total", "nz_emi/total/NZ"])
        self.assertEqual(spec.horizons_seconds, (3600,))
        self.assertEqual(spec.target_quantiles, (0.999,))
        expected_sha = compute_spec_sha256(spec)

        code, stdout, stderr = _invoke(["validate-spec", str(SMOKE_PRESET)])
        self.assertEqual(code, 0, stderr)
        self.assertIn("Valid spec canonical_smoke", stdout)
        self.assertIn(f"sha256={expected_sha}", stdout)

        jcode, jout, jerr = _invoke(["validate-spec", str(SMOKE_PRESET), "--json"])
        self.assertEqual(jcode, 0, jerr)
        parsed = json.loads(jout)
        self.assertEqual(parsed, {"name": "canonical_smoke", "mode": "verify", "models": 1, "series": 2, "sha256": expected_sha})

        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "bad.yaml"
            bad.write_text("name: broken\nmode: verify\n", encoding="utf-8")
            ecode, _, eerr = _invoke(["validate-spec", str(bad)])
            self.assertNotEqual(ecode, 0)
            self.assertIn("Error:", eerr)

        mcode, _, merr = _invoke(["validate-spec", str(SMOKE_PRESET.parent / "missing.yaml")])
        self.assertNotEqual(mcode, 0)
        self.assertIn("Error:", merr)

    def test_list_command_text_and_json_with_direct_and_trainable_registries(self) -> None:
        code, stdout, stderr = _invoke(["list"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("Direct forecasters:", stdout)
        self.assertIn("persistence (v1)", stdout)
        self.assertIn("persistence_residual_quantile (v1)", stdout)
        self.assertIn("seasonal_quantile (v1)", stdout)
        self.assertIn("mstl_block_bootstrap", stdout)
        self.assertIn("empirical_copula", stdout)
        self.assertIn("pinball_kw (lower_is_better)", stdout)
        self.assertIn("coverage_pct (higher_is_better)", stdout)

        reg = build_test_registry()
        jcode, jout, jerr = _invoke(["list", "--json"], forecaster_registry=reg)
        self.assertEqual(jcode, 0, jerr)
        payload = json.loads(jout)
        self.assertEqual([m["name"] for m in payload["direct_forecasters"]], ["persistence", "persistence_residual_quantile", "seasonal_quantile"])
        self.assertEqual([m["name"] for m in payload["trainable_forecasters"]], ["quantile_margin"])
        self.assertIn("mstl_block_bootstrap", payload["generators"])
        self.assertIn("pinball_kw", [m["name"] for m in payload["metrics"]])

    def test_list_artifacts_empty_populated_env_default_and_missing_dir_error(self) -> None:
        ecode, _, eerr = _invoke(["list-artifacts"])
        self.assertNotEqual(ecode, 0)
        self.assertIn("--artifacts-dir is required", eerr)

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = pathlib.Path(tmp) / "artifacts"
            code0, out0, err0 = _invoke(["list-artifacts", "--artifacts-dir", str(art_dir)])
            self.assertEqual(code0, 0, err0)
            self.assertEqual(out0.strip(), "(no artifacts)")

            store = LocalForecasterStore(art_dir, default_registry())
            prov = ArtifactProvenance(
                "pers-001", (SeriesRef("heatpump", "fleet_total"),), T0, 3600, 0.999, T0 + 300,
            )
            store.save(PersistenceForecaster(), prov)

            code1, out1, err1 = _invoke(["list-artifacts", "--artifacts-dir", str(art_dir)])
            self.assertEqual(code1, 0, err1)
            self.assertIn("pers-001", out1)
            self.assertIn("heatpump/fleet_total", out1)

            jcode, jout, jerr = _invoke(
                ["list-artifacts", "--json"], env={"FORECAST_BACKTEST_DIR": tmp},
            )
            self.assertEqual(jcode, 0, jerr)
            items = json.loads(jout)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["artifact_id"], "pers-001")

    def test_module_entrypoint_runs_validate_spec_via_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "backtesting", "validate-spec", str(SMOKE_PRESET)],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Valid spec canonical_smoke", proc.stdout)


def _seed_parquet_fixture(data_dir: pathlib.Path, *, days: int = 7) -> None:
    store = DuckDbParquetStore(data_dir)
    steps = days * 288
    with StateDb(store.state_db_path) as db:
        db.replace_entity_hierarchy("nz_emi", [HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1))])
        db.upsert_entities([
            Entity("heatpump", "HP1", "Site 1", (), T0 - 86400, T0 + steps * INTERVAL_SECONDS),
            Entity("nz_emi", "OTA2201", "Otahuhu", (), T0 - 86400, T0 + steps * INTERVAL_SECONDS),
        ])
    obs: list[Observation] = []
    for i in range(steps):
        ts = T0 + i * INTERVAL_SECONDS
        wave = 10.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0) + 1.5 * math.cos(i / 7.0)
        obs.append(Observation(ts, "heatpump", "HP1", round(50.0 + wave, 4), False, Quality.RECONCILED))
        obs.append(Observation(ts, "nz_emi", "OTA2201", round(200.0 + 2.0 * wave, 4), False, Quality.RECONCILED))
    store.write_observations(obs)


class CliRunEndToEndTest(unittest.TestCase):
    _tmp_data: tempfile.TemporaryDirectory[str]
    data_dir: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_data = tempfile.TemporaryDirectory()
        cls.data_dir = pathlib.Path(cls._tmp_data.name)
        _seed_parquet_fixture(cls.data_dir, days=7)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_data.cleanup()

    def test_run_smoke_preset_snapshot_chain_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out1, out2 = root / "run1", root / "run2"
            snap1, snap2 = root / "snap1.json", root / "snap2.json"

            code1, stdout1, stderr1 = _invoke([
                "run", "--spec", str(SMOKE_PRESET), "--data-dir", str(self.data_dir),
                "--out-dir", str(out1), "--run-id", "smoke-1", "--snapshot-out", str(snap1), "--json",
            ])
            self.assertEqual(code1, 0, stderr1)
            res1 = json.loads(stdout1)
            self.assertEqual(res1["run_id"], "smoke-1")
            self.assertEqual([r["series_id"] for r in res1["results"]], ["heatpump/fleet_total", "nz_emi/total/NZ"])
            self.assertTrue((out1 / "run_result.json").is_file())
            self.assertTrue((out1 / "predictions.csv").is_file())
            self.assertTrue((out1 / "checkpoints.sqlite").is_file())
            parsed_snap1 = SectionSnapshot.from_dict(json.loads(snap1.read_text(encoding="utf-8")))
            self.assertEqual(parsed_snap1.section_id, "models")
            self.assertEqual([r["runId"] for r in parsed_snap1.payload["recentRuns"]], ["smoke-1"])

            code2, stdout2, stderr2 = _invoke([
                "run", "--spec", str(SMOKE_PRESET), "--data-dir", str(self.data_dir),
                "--out-dir", str(out2), "--run-id", "smoke-2",
                "--snapshot-out", str(snap2), "--previous-snapshot", str(snap1),
            ])
            self.assertEqual(code2, 0, stderr2)
            self.assertIn("MODEL\tSERIES", stdout2)
            self.assertIn("heatpump/fleet_total", stdout2)
            self.assertIn(f"snapshot={snap2}", stdout2)
            parsed_snap2 = SectionSnapshot.from_dict(json.loads(snap2.read_text(encoding="utf-8")))
            self.assertEqual([r["runId"] for r in parsed_snap2.payload["recentRuns"]], ["smoke-2", "smoke-1"])

            rcode, rout, rerr = _invoke([
                "run", "--spec", str(SMOKE_PRESET), "--data-dir", str(self.data_dir),
                "--out-dir", str(out1), "--resume-run-id", "smoke-1", "--json",
            ])
            self.assertEqual(rcode, 0, rerr)
            self.assertEqual(json.loads(rout)["run_id"], "smoke-1")

            mcode, _, merr = _invoke([
                "run", "--data-dir", str(self.data_dir), "--out-dir", str(out1), "--resume-run-id", "smoke-1",
                "--models", "persistence", "--series", "heatpump/fleet_total",
                "--start-date", "2025-12-01", "--end-date", "2025-12-03", "--initial-train-days", "1",
            ])
            self.assertNotEqual(mcode, 0)
            self.assertIn("Error:", merr)

    def test_run_lock_contention_exits_nonzero_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            lock_path = root / "run.lock"
            with RunLock(lock_path):
                code, _, stderr = _invoke([
                    "run", "--spec", str(SMOKE_PRESET), "--data-dir", str(self.data_dir),
                    "--out-dir", str(root / "out"), "--lock-path", str(lock_path),
                ])
            self.assertNotEqual(code, 0)
            self.assertIn("Lock contention:", stderr)

    def test_run_adhoc_train_verify_gcs_sync_artifact_reload_and_env_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bt_dir = root / "backtest"
            obj_store = RecordingObjectStore()
            reg = build_test_registry()
            env = {
                "FORECAST_DATA_DIR": str(self.data_dir),
                "FORECAST_BACKTEST_DIR": str(bt_dir),
                "FORECAST_ARTIFACT_BUCKET": "gs://test-bucket/backtest-artifacts",
            }
            code, stdout, stderr = _invoke(
                [
                    "run", "--mode", "train_and_verify", "--models", "quantile_margin",
                    "--series", "heatpump:fleet_total,nz_emi:total:NZ",
                    "--start-date", "2025-12-01", "--end-date", "2025-12-04",
                    "--initial-train-days", "1", "--stride-seconds", "3600",
                    "--horizon-seconds", "3600", "--target-quantile", "0.999",
                    "--save-artifact-prefix", "nightly", "--out-dir", str(root / "train_out"), "--json",
                ],
                env=env, forecaster_registry=reg, object_store=obj_store,
            )
            self.assertEqual(code, 0, stderr)
            payload = json.loads(stdout)
            self.assertEqual(len(payload["results"]), 2)
            art_id = payload["results"][0]["saved_artifact_id"]
            self.assertTrue(art_id and art_id.startswith("nightly"))
            self.assertEqual(payload["results"][1]["saved_artifact_id"], art_id)
            self.assertEqual(payload["results"][0]["gcs_uri"], payload["results"][1]["gcs_uri"])
            rsync_calls = [c for c in obj_store.calls if c[0] == "rsync"]
            self.assertEqual(len(rsync_calls), 1)
            self.assertTrue(rsync_calls[0][2].startswith("gs://test-bucket/backtest-artifacts/"))
            self.assertEqual(payload["candidate_publish"]["published_count"], 1)
            self.assertEqual(payload["candidate_publish"]["registry_size"], 1)
            reg_after_train = GcsCandidateRegistryStore(obj_store, env["FORECAST_ARTIFACT_BUCKET"]).load()
            assert reg_after_train is not None
            self.assertEqual([c.artifact_id for c in reg_after_train.candidates], [art_id])

            acode, aout, aerr = _invoke(
                ["list-artifacts", "--json"], env=env, forecaster_registry=reg,
            )
            self.assertEqual(acode, 0, aerr)
            manifests = json.loads(aout)
            self.assertEqual(len(manifests), 1)
            self.assertEqual(len(manifests[0]["series"]), 2)

            tcode, tout, terr = _invoke(["list-artifacts"], env=env, forecaster_registry=reg)
            self.assertEqual(tcode, 0, terr)
            self.assertIn("heatpump/fleet_total,nz_emi/total/NZ", tout)

            vcode, vout, verr = _invoke(
                [
                    "run", "--mode", "verify", "--models", f"artifact:{art_id}",
                    "--series", "heatpump/fleet_total,nz_emi/total/NZ", "--start-date", "2025-12-04",
                    "--end-date", "2025-12-06", "--initial-train-days", "1",
                    "--stride-seconds", "3600", "--out-dir", str(root / "art_out"), "--json",
                ],
                env=env, forecaster_registry=reg, object_store=obj_store,
            )
            self.assertEqual(vcode, 0, verr)
            vresults = json.loads(vout)["results"]
            self.assertEqual(len(vresults), 2)
            self.assertTrue(all(r["model_alias"] == art_id[:63] for r in vresults))
            self.assertEqual(json.loads(vout)["candidate_publish"]["published_count"], 1)

    def test_run_models_all_and_candidate_publish_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bt_dir = root / "backtest"
            obj_store = RecordingObjectStore()
            env = {
                "FORECAST_DATA_DIR": str(self.data_dir),
                "FORECAST_BACKTEST_DIR": str(bt_dir),
                "FORECAST_ARTIFACT_BUCKET": "gs://test-bucket/backtest-artifacts",
            }
            # --models all expands direct models in verify mode and auto-publishes candidates.json.
            code, stdout, stderr = _invoke(
                [
                    "run", "--mode", "verify", "--models", "all,persistence",
                    "--series", "heatpump/fleet_total,nz_emi/total/NZ",
                    "--start-date", "2025-12-01", "--end-date", "2025-12-07",
                    "--initial-train-days", "4", "--stride-seconds", "3600",
                    "--out-dir", str(root / "all_verify"), "--json",
                ],
                env=env, object_store=obj_store,
            )
            self.assertEqual(code, 0, stderr)
            payload = json.loads(stdout)
            self.assertEqual(
                sorted({r["model_alias"] for r in payload["results"]}),
                ["persistence", "persistence_residual_quantile", "seasonal_quantile"],
            )
            self.assertEqual(payload["candidate_publish"]["published_count"], 3)
            self.assertEqual(payload["candidate_publish"]["registry_size"], 3)

            # --no-publish-candidates skips publishing to GCS completely.
            obj_store_noop = RecordingObjectStore()
            ncode, nout, nerr = _invoke(
                [
                    "run", "--mode", "verify", "--models", "persistence",
                    "--series", "heatpump/fleet_total,nz_emi/total/NZ",
                    "--start-date", "2025-12-01", "--end-date", "2025-12-04",
                    "--initial-train-days", "1", "--stride-seconds", "3600",
                    "--no-publish-candidates", "--out-dir", str(root / "no_pub"), "--json",
                ],
                env=env, object_store=obj_store_noop,
            )
            self.assertEqual(ncode, 0, nerr)
            self.assertIsNone(json.loads(nout)["candidate_publish"])
            self.assertEqual(obj_store_noop.calls, [])

            # --models all in train_and_verify mode expands trainable models.
            tcode, tout, terr = _invoke(
                [
                    "run", "--mode", "train_and_verify", "--models", "all",
                    "--series", "heatpump/fleet_total,nz_emi/total/NZ",
                    "--start-date", "2025-12-01", "--end-date", "2025-12-04",
                    "--initial-train-days", "1", "--stride-seconds", "3600",
                    "--out-dir", str(root / "all_train"),
                ],
                env=env, forecaster_registry=build_test_registry(), object_store=obj_store,
            )
            self.assertEqual(tcode, 0, terr)
            self.assertIn("quantile_margin", tout)
            self.assertIn("candidates=published 1 (total=4)", tout)

            # Non-canonical single-series run prints candidates=skipped without touching GCS.
            obj_store_skip = RecordingObjectStore()
            scode, sout, serr = _invoke(
                [
                    "run", "--mode", "verify", "--models", "persistence",
                    "--series", "heatpump/fleet_total",
                    "--start-date", "2025-12-01", "--end-date", "2025-12-04",
                    "--initial-train-days", "1", "--stride-seconds", "3600",
                    "--out-dir", str(root / "skip_pub"),
                ],
                env=env, object_store=obj_store_skip,
            )
            self.assertEqual(scode, 0, serr)
            self.assertIn("candidates=skipped (no_canonical_candidates)", sout)
            self.assertEqual(obj_store_skip.calls, [])

            # Empty registry slice fails cleanly on --models all.
            ecode1, _, eerr1 = _invoke(
                [
                    "run", "--mode", "verify", "--models", "all",
                    "--series", "heatpump/fleet_total", "--data-dir", str(self.data_dir),
                    "--out-dir", str(root / "empty_direct"),
                ],
                forecaster_registry=ForecasterRegistry(),
            )
            self.assertNotEqual(ecode1, 0)
            self.assertIn("no direct forecasters registered", eerr1)

            ecode2, _, eerr2 = _invoke(
                [
                    "run", "--mode", "train_and_verify", "--models", "all",
                    "--series", "heatpump/fleet_total", "--data-dir", str(self.data_dir),
                    "--out-dir", str(root / "empty_trainable"),
                ],
                forecaster_registry=default_registry(),
            )
            self.assertNotEqual(ecode2, 0)
            self.assertIn("no trainable forecasters registered", eerr2)

    def test_run_adhoc_verify_persistence_and_seasonal_quantile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, stdout, stderr = _invoke([
                "run", "--mode", "verify", "--models", "persistence,seasonal_quantile",
                "--series", "heatpump/fleet_total,nz_emi/total/NZ",
                "--start-date", "2025-12-01", "--end-date", "2025-12-07",
                "--initial-train-days", "4", "--stride-seconds", "3600",
                "--horizon-seconds", "3600", "--target-quantile", "0.999",
                "--data-dir", str(self.data_dir), "--out-dir", str(pathlib.Path(tmp) / "sq_out"), "--json",
            ])
            self.assertEqual(code, 0, stderr)
            results = json.loads(stdout)["results"]
            self.assertEqual(len(results), 4)
            sq_results = [r for r in results if r["model_alias"] == "seasonal_quantile"]
            self.assertEqual(len(sq_results), 2)
            for row in sq_results:
                self.assertEqual(row["abstention_rate_pct"], 0.0)
                self.assertIsNotNone(row["mean_pinball_kw"])
                self.assertIsNotNone(row["coverage_pct"])

    def test_run_adhoc_monte_carlo_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            code, stdout, stderr = _invoke([
                "run", "--mode", "monte_carlo", "--models", "persistence",
                "--series", "heatpump/fleet_total", "--start-date", "2025-12-01",
                "--end-date", "2025-12-03", "--initial-train-days", "1",
                "--stride-seconds", "3600", "--mc-trials", "2",
                "--data-dir", str(self.data_dir), "--out-dir", str(root / "mc_out"), "--json",
            ])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(stdout)["mode"], "monte_carlo")

            bad_cases = [
                ["run", "--spec", str(SMOKE_PRESET), "--mode", "verify", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e1")],
                ["run", "--spec", str(SMOKE_PRESET), "--out-dir", str(root / "e2")],
                ["run", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e3")],
                ["run", "--models", "persistence", "--series", "badref", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e4")],
                ["run", "--models", "persistence", "--series", "heatpump/fleet_total", "--start-date", "20251201", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e5")],
                ["run", "--mode", "verify", "--models", "persistence", "--series", "heatpump/fleet_total", "--mc-trials", "3", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e6")],
                ["run", "--mode", "monte_carlo", "--models", "persistence", "--series", "heatpump/fleet_total", "--mc-trials", "0", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e7")],
                ["run", "--spec", str(SMOKE_PRESET), "--previous-snapshot", str(root / "p.json"), "--data-dir", str(self.data_dir), "--out-dir", str(root / "e8")],
                ["run", "--spec", str(SMOKE_PRESET), "--run-id", "a", "--resume-run-id", "b", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e9")],
                ["run", "--spec", str(SMOKE_PRESET), "--artifact-bucket", "gs://b/p", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e10")],
                ["run", "--models", "unknown_model", "--series", "heatpump/fleet_total", "--data-dir", str(self.data_dir), "--out-dir", str(root / "e11")],
            ]
            for argv in bad_cases:
                with self.subTest(argv=argv):
                    ecode, _, eerr = _invoke(argv)
                    self.assertNotEqual(ecode, 0)
                    self.assertIn("Error:", eerr)


if __name__ == "__main__":
    unittest.main()
