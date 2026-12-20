from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import pathlib
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting import (
    ArtifactProvenance,
    ForecastRequest,
    InMemoryForecasterStore,
    LocalForecasterStore,
)

from backtesting.checkpoint import (
    BacktestLockError,
    CheckpointMismatchError,
    InMemoryCheckpointStore,
    RunLock,
    SqliteCheckpointStore,
)
from backtesting.engine import BacktestRunResult
from backtesting.runner import PREDICTION_CSV_COLUMNS, BacktestRunner, compute_spec_sha256
from backtesting.specs import (
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    StressConfig,
    WalkForwardPolicy,
)
from backtesting.staging import StagingConfig
from backtesting.tests.fixtures import (
    SERIES,
    SERIES_HP,
    SERIES_NZ,
    T0,
    QuantileMarginForecaster,
    RecordingObjectStore,
    build_test_registry,
    make_diurnal_loader,
    make_multi_series_loader,
)


class VerifyAndTrainRunnerTest(unittest.TestCase):
    def test_verify_mode_persistence_artifact_and_future_artifact_rejection(self) -> None:
        loader = make_diurnal_loader(T0, steps=120)
        reg = build_test_registry()
        store = InMemoryForecasterStore(reg)
        store.save(QuantileMarginForecaster(12.0), ArtifactProvenance("art-v1", (SERIES,), T0 + 3600, 3600, 0.999, T0))
        spec = ExperimentSpec(
            "verify-exp", RunMode.VERIFY,
            (
                ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("art_model", "quantile_margin", ModelKind.ARTIFACT, artifact_id="art-v1"),
            ),
            (SERIES,), HistorySubset(T0, T0 + 10 * 3600),
            WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800),
        )
        clock = FakeClock(datetime(2025, 12, 2, 0, 0, tzinfo=timezone.utc))
        runner = BacktestRunner(
            loader, forecaster_registry=reg, forecaster_store=store,
            checkpoint_store=InMemoryCheckpointStore(), clock=clock,
        )
        res = runner.run(spec, run_id="verify-run-1")
        self.assertEqual(res.spec_sha256, compute_spec_sha256(spec))
        self.assertEqual(len(res.results), 2)
        self.assertEqual(res.results[0].model_alias, "persist")
        self.assertEqual(res.results[1].model_alias, "art_model")
        self.assertIsNone(res.results[1].saved_artifact)
        self.assertGreater(res.results[1].overall.pinball_skill_score or -1.0, 0.0)

        store.save(QuantileMarginForecaster(12.0), ArtifactProvenance("art-fut", (SERIES,), T0 + 6 * 3600, 3600, 0.999, T0))
        bad_spec = ExperimentSpec(
            "verify-fut", RunMode.VERIFY,
            (ModelCandidateSpec("fut", "quantile_margin", ModelKind.ARTIFACT, artifact_id="art-fut"),),
            (SERIES,), spec.subset, spec.walk_forward,
        )
        with self.assertRaisesRegex(ValueError, "Lookahead violation"):
            runner.run(bad_spec, run_id="verify-run-bad")

    def test_train_and_verify_saves_artifact_syncs_gcs_and_exports_json_and_csv(self) -> None:
        loader = make_diurnal_loader(T0, steps=144)
        fit_log: list[tuple[int, int, int, int]] = []
        reg = build_test_registry(fit_log=fit_log)
        spec = ExperimentSpec(
            "tv-exp", RunMode.TRAIN_AND_VERIFY,
            (
                ModelCandidateSpec(
                    "qm", "quantile_margin", ModelKind.TRAINABLE,
                    params=(("lookback_seconds", 8 * 3600), ("scale", 0.4), ("abstain_mod", 5)),
                ),
            ),
            (SERIES,), HistorySubset(T0, T0 + 12 * 3600),
            WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800),
            save_artifact_prefix="prod-tv",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            art_store = LocalForecasterStore(root / "artifacts", reg)
            gcs = RecordingObjectStore()
            out_dir = root / "out"
            lock_path = root / "run.lock"
            clock = FakeClock(datetime(2025, 12, 2, 6, 0, tzinfo=timezone.utc))
            runner = BacktestRunner(
                loader, forecaster_registry=reg, forecaster_store=art_store,
                checkpoint_store=InMemoryCheckpointStore(), object_store=gcs,
                artifact_bucket_uri="gs://forecast-backtest/backtest-artifacts",
                staging_config=StagingConfig(chunk_seconds=4 * 3600), clock=clock,
            )
            res = runner.run(spec, run_id="tv-run-1", out_dir=out_dir, lock_path=lock_path)
            self.assertEqual(len(res.results), 1)
            item = res.results[0]
            self.assertEqual(len(fit_log), len(item.folds) + 1)
            for fold, (as_of, min_ts, max_ts, _) in zip(item.folds, fit_log[:-1], strict=True):
                self.assertEqual(as_of, fold.train_as_of_utc)
                self.assertGreaterEqual(min_ts, fold.train_start_utc)
                self.assertLessEqual(max_ts, fold.train_as_of_utc)
            self.assertEqual(fit_log[-1][0], spec.subset.end_utc - INTERVAL_SECONDS)
            self.assertIsNotNone(item.overall.pinball_skill_score)
            self.assertIsNotNone(item.overall.fallback_pinball_kw)

            saved = item.saved_artifact
            assert saved is not None
            self.assertTrue(saved.artifact_id.startswith("prod-tv-"))
            self.assertEqual(saved.gcs_uri, f"gs://forecast-backtest/backtest-artifacts/{saved.artifact_id}")
            self.assertEqual(len(gcs.calls), 1)
            self.assertIn(f"{saved.gcs_uri}/manifest.json", gcs.objects)
            self.assertIn(f"{saved.gcs_uri}/payload.bin", gcs.objects)
            loaded = art_store.load(saved.artifact_id)
            self.assertEqual(loaded.manifest.tags_dict["run_id"], "tv-run-1")
            self.assertEqual(loaded.manifest.tags_dict["model_alias"], "qm")
            trainable_ref = reg.create_trainable("quantile_margin", {"lookback_seconds": 8 * 3600, "scale": 0.4, "abstain_mod": 5})
            ref_fc = trainable_ref.fit(
                (loader.load_context(SERIES, spec.subset.end_utc - INTERVAL_SECONDS, trainable_ref.train_history),),
                horizon_seconds=3600, target_quantile=0.999,
            )
            ctx = loader.load_context(SERIES, spec.subset.end_utc - INTERVAL_SECONDS, loaded.forecaster.spec.history)
            req = ForecastRequest(spec.subset.end_utc - INTERVAL_SECONDS, 3600, 0.999)
            self.assertEqual(loaded.forecaster.predict(ctx, req), ref_fc.predict(ctx, req))

            result_json = out_dir / "run_result.json"
            preds_csv = out_dir / "predictions.csv"
            self.assertTrue(result_json.is_file())
            self.assertTrue(preds_csv.is_file())
            self.assertEqual(res.predictions_path, str(preds_csv))
            loaded_res = BacktestRunResult.from_dict(json.loads(result_json.read_text(encoding="utf-8")))
            self.assertEqual(loaded_res.to_dict(), res.to_dict())
            self.assertEqual(loaded_res.results, res.results)
            with (out_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(tuple(rows[0]), PREDICTION_CSV_COLUMNS)
            self.assertEqual(len(rows) - 1, item.overall.total_slots)

    def test_train_and_verify_multi_series_produces_one_shared_artifact_and_resumes_cleanly(self) -> None:
        loader = make_multi_series_loader(T0, steps=120)
        fit_log: list[tuple[int, int, int, int]] = []
        fit_series: list[tuple[str, ...]] = []
        reg = build_test_registry(fit_log=fit_log, fit_series_log=fit_series)
        spec = ExperimentSpec(
            "joint-tv", RunMode.TRAIN_AND_VERIFY,
            (
                ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.35),)),
            ),
            (SERIES_HP, SERIES_NZ), HistorySubset(T0, T0 + 10 * 3600),
            WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800),
            save_artifact_prefix="weekly",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            art_store = LocalForecasterStore(root / "artifacts", reg)
            gcs = RecordingObjectStore()
            runner = BacktestRunner(
                loader, forecaster_registry=reg, forecaster_store=art_store,
                checkpoint_store=InMemoryCheckpointStore(), object_store=gcs,
                artifact_bucket_uri="gs://forecast-backtest/backtest-artifacts",
            )
            res = runner.run(spec, run_id="joint-run-1", out_dir=root / "clean")
            self.assertEqual(
                [(r.model_alias, r.series) for r in res.results],
                [("persist", SERIES_HP), ("persist", SERIES_NZ), ("qm", SERIES_HP), ("qm", SERIES_NZ)],
            )
            qm_hp, qm_nz = res.results[2], res.results[3]
            self.assertEqual(len(fit_log), len(qm_hp.folds) + 1)
            self.assertTrue(all(s == (SERIES_HP.canonical_id, SERIES_NZ.canonical_id) for s in fit_series))
            self.assertIsNotNone(qm_hp.saved_artifact)
            self.assertEqual(qm_hp.saved_artifact, qm_nz.saved_artifact)
            assert qm_hp.saved_artifact is not None
            self.assertEqual(len(gcs.calls), 1)
            self.assertEqual(len(art_store.list_manifests()), 1)
            self.assertEqual([m.artifact_id for m in art_store.list_manifests(series=SERIES_HP)], [qm_hp.saved_artifact.artifact_id])
            self.assertEqual([m.artifact_id for m in art_store.list_manifests(series=SERIES_NZ)], [qm_hp.saved_artifact.artifact_id])

            verify_loader = make_multi_series_loader(T0, steps=168)
            verify_spec = ExperimentSpec(
                "verify-joint", RunMode.VERIFY,
                (ModelCandidateSpec("saved_qm", "quantile_margin", ModelKind.ARTIFACT, artifact_id=qm_hp.saved_artifact.artifact_id),),
                (SERIES_HP, SERIES_NZ), HistorySubset(T0 + 10 * 3600, T0 + 14 * 3600),
                WalkForwardPolicy("expanding", initial_train_seconds=3600, origin_stride_seconds=1800),
            )
            verify_res = BacktestRunner(verify_loader, forecaster_registry=reg, forecaster_store=art_store).run(verify_spec, run_id="verify-joint-1")
            self.assertEqual(len(verify_res.results), 2)
            self.assertTrue(all(r.overall.evaluated_slots > 0 for r in verify_res.results))

            db_path, resume_out = root / "ckpt.sqlite3", root / "resumed"
            crash_log: list[tuple[int, int, int, int]] = []
            with SqliteCheckpointStore(db_path) as ckpt:
                with self.assertRaisesRegex(RuntimeError, "Simulated crash"):
                    BacktestRunner(
                        loader, forecaster_registry=build_test_registry(fit_log=crash_log, fail_on_call=2),
                        forecaster_store=art_store, checkpoint_store=ckpt,
                    ).run(spec, run_id="joint-crash", out_dir=resume_out)
                resume_log: list[tuple[int, int, int, int]] = []
                resumed = BacktestRunner(
                    loader, forecaster_registry=build_test_registry(fit_log=resume_log),
                    forecaster_store=art_store, checkpoint_store=ckpt,
                ).run(spec, run_id="joint-crash", out_dir=resume_out, resume=True)
            self.assertEqual(len(resume_log), 3)
            self.assertAlmostEqual(resumed.results[2].overall.mean_pinball_kw or 0.0, qm_hp.overall.mean_pinball_kw or 0.0, places=12)
            self.assertAlmostEqual(resumed.results[3].overall.mean_pinball_kw or 0.0, qm_nz.overall.mean_pinball_kw or 0.0, places=12)
            with (resume_out / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                resumed_rows = list(csv.reader(fh))
            self.assertEqual(len(resumed_rows) - 1, sum(r.overall.total_slots for r in res.results))

    def test_run_lock_contention_and_runner_validation_guards(self) -> None:
        loader = make_diurnal_loader(T0, steps=60)
        spec = ExperimentSpec(
            "lock-exp", RunMode.VERIFY, (ModelCandidateSpec("p", "persistence", ModelKind.DIRECT),),
            (SERIES,), HistorySubset(T0, T0 + 5 * 3600), WalkForwardPolicy("expanding", 2 * 3600, origin_stride_seconds=1800),
        )
        runner = BacktestRunner(loader)
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = pathlib.Path(tmp) / "active.lock"
            with RunLock(lock_path):
                with self.assertRaises(BacktestLockError):
                    runner.run(spec, run_id="blocked-run", lock_path=lock_path)
        with self.assertRaisesRegex(ValueError, "resume=True requires a checkpoint_store"):
            runner.run(spec, run_id="no-ckpt", resume=True)
        with self.assertRaises(ValueError):
            BacktestRunner(loader, object_store=RecordingObjectStore(), artifact_bucket_uri=None)
        with self.assertRaises(TypeError):
            BacktestRunner(
                loader, forecaster_store=InMemoryForecasterStore(build_test_registry()),
                object_store=RecordingObjectStore(), artifact_bucket_uri="gs://bucket/prefix",
            )
        with self.assertRaises(TypeError):
            compute_spec_sha256("not-a-spec")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BacktestRunner("not-a-loader")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BacktestRunner(loader, staging_config="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            runner.run(spec, run_id="bad-resume", resume="yes")  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as tmp:
            local_store = LocalForecasterStore(pathlib.Path(tmp), build_test_registry())
            with self.assertRaises(ValueError):
                BacktestRunner(loader, forecaster_store=local_store, object_store=RecordingObjectStore(), artifact_bucket_uri="http://bad")
            with self.assertRaises(TypeError):
                BacktestRunner(loader, forecaster_store=local_store, object_store="bad", artifact_bucket_uri="gs://b/p")  # type: ignore[arg-type]


class CheckpointResumeAndMonteCarloRunnerTest(unittest.TestCase):
    def test_sqlite_checkpoint_interrupt_resume_skips_completed_folds_and_rejects_mismatch(self) -> None:
        loader = make_diurnal_loader(T0, steps=120)
        spec = ExperimentSpec(
            "resume-exp", RunMode.TRAIN_AND_VERIFY,
            (ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.35),)),),
            (SERIES,), HistorySubset(T0, T0 + 10 * 3600),
            WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            db_path, out_dir = root / "ckpt.sqlite3", root / "out"
            art_store = LocalForecasterStore(root / "artifacts", build_test_registry())
            log1: list[tuple[int, int, int, int]] = []
            with SqliteCheckpointStore(db_path) as ckpt:
                failing_runner = BacktestRunner(
                    loader, forecaster_registry=build_test_registry(fit_log=log1, fail_on_call=2),
                    forecaster_store=art_store, checkpoint_store=ckpt,
                )
                with self.assertRaisesRegex(RuntimeError, "Simulated crash"):
                    failing_runner.run(spec, run_id="run-crash", out_dir=out_dir)
                self.assertEqual(len(ckpt.list_completed("run-crash")), 1)
                self.assertEqual(len(log1), 2)

            csv_lines_after_crash = (out_dir / "predictions.csv").read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(csv_lines_after_crash), 1)

            altered = ExperimentSpec(
                spec.name, spec.mode, spec.models, spec.series, spec.subset,
                WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=3600),
            )
            with SqliteCheckpointStore(db_path) as ckpt:
                reg2_log: list[tuple[int, int, int, int]] = []
                resumed_runner = BacktestRunner(
                    loader, forecaster_registry=build_test_registry(fit_log=reg2_log),
                    forecaster_store=art_store, checkpoint_store=ckpt,
                )
                with self.assertRaises(CheckpointMismatchError):
                    resumed_runner.run(altered, run_id="run-crash", out_dir=out_dir, resume=True)
                self.assertEqual(len((out_dir / "predictions.csv").read_text(encoding="utf-8").splitlines()), len(csv_lines_after_crash))

                resumed = resumed_runner.run(spec, run_id="run-crash", out_dir=out_dir, resume=True)
                self.assertEqual(len(reg2_log), 3)
                self.assertEqual(len(resumed.results[0].folds), 3)
                self.assertIsNotNone(resumed.results[0].saved_artifact)

            clean = BacktestRunner(loader, forecaster_registry=build_test_registry()).run(spec, run_id="run-clean")
            self.assertAlmostEqual(
                resumed.results[0].overall.mean_pinball_kw or 0.0,
                clean.results[0].overall.mean_pinball_kw or 0.0,
                places=12,
            )
            with (out_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                all_rows = list(csv.reader(fh))
            self.assertEqual(len(all_rows) - 1, clean.results[0].overall.total_slots)

    def test_monte_carlo_both_modes_determinism_and_trial_checkpoint_resume(self) -> None:
        cal_end = T0 + 2 * 86400
        loader = make_diurnal_loader(T0, steps=2 * 288)
        mc_eval = MonteCarloSpec(
            T0, cal_end, duration_seconds=12 * 3600, generator="empirical_copula",
            trials=2, seed_base=55, train_on_synthetic=False, stress=StressConfig(residual_scale=1.15),
        )
        spec_eval = ExperimentSpec(
            "mc-eval", RunMode.MONTE_CARLO,
            (ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.3),)),),
            (SERIES,), HistorySubset(T0, cal_end),
            WalkForwardPolicy("expanding", initial_train_seconds=86400, origin_stride_seconds=3600),
            monte_carlo=mc_eval,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "mc-out"
            r1 = BacktestRunner(loader, forecaster_registry=build_test_registry()).run(spec_eval, run_id="mc-1", out_dir=out_dir)
            r2 = BacktestRunner(loader, forecaster_registry=build_test_registry()).run(spec_eval, run_id="mc-2")
            self.assertEqual(r1.results[0].monte_carlo, r2.results[0].monte_carlo)
            assert r1.results[0].monte_carlo is not None
            self.assertEqual(r1.results[0].monte_carlo.trial_count, 2)
            with (out_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertTrue(all(row[4] == "trial" for row in rows[1:]))

        mc_train = MonteCarloSpec(
            T0, cal_end, duration_seconds=8 * 3600, generator="empirical_copula",
            trials=2, seed_base=9, train_on_synthetic=True,
        )
        spec_train = ExperimentSpec(
            "mc-train", RunMode.MONTE_CARLO,
            (ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.3),)),),
            (SERIES,), HistorySubset(T0, cal_end),
            WalkForwardPolicy("expanding", initial_train_seconds=4 * 3600, origin_stride_seconds=3600),
            monte_carlo=mc_train,
        )
        ckpt = InMemoryCheckpointStore()
        crash_log: list[tuple[int, int, int, int]] = []
        with self.assertRaisesRegex(RuntimeError, "Simulated crash"):
            BacktestRunner(
                loader, forecaster_registry=build_test_registry(fit_log=crash_log, fail_on_call=2),
                checkpoint_store=ckpt,
            ).run(spec_train, run_id="mc-resume")
        self.assertEqual(len(ckpt.list_completed("mc-resume")), 1)
        resume_log: list[tuple[int, int, int, int]] = []
        resumed = BacktestRunner(
            loader, forecaster_registry=build_test_registry(fit_log=resume_log), checkpoint_store=ckpt,
        ).run(spec_train, run_id="mc-resume", resume=True)
        self.assertEqual(len(resume_log), 1)
        assert resumed.results[0].monte_carlo is not None
        self.assertEqual(resumed.results[0].monte_carlo.trial_count, 2)


    def test_runner_skips_incompatible_horizon_models_and_records_reasons(self) -> None:
        from forecasting import Forecast, ForecastContext, Forecaster, ForecasterSpec, HistorySpec

        class _CappedForecaster(Forecaster):
            def __init__(self) -> None:
                self._spec = ForecasterSpec("capped_h1", "1", HistorySpec(3600))

            @property
            def spec(self) -> ForecasterSpec:
                return self._spec

            def can_predict(self, horizon_seconds: int, *, available_history_seconds: int | None = None) -> tuple[bool, str | None]:
                if horizon_seconds > 3600:
                    return (False, "exceeds 1h cap")
                return (True, None)

            def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
                latest = context.target.latest_valid
                if latest is None or latest.load_kw is None:
                    return None
                return Forecast(context.series, request.origin_utc, request.horizon_seconds, request.target_quantile, latest.load_kw, "capped_h1", "1")

        loader = make_diurnal_loader(T0, steps=144)
        reg = build_test_registry()
        reg.register(_CappedForecaster().spec, lambda _p: _CappedForecaster())
        spec = ExperimentSpec(
            "cap-exp", RunMode.VERIFY,
            (
                ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("capped_h1", "capped_h1", ModelKind.DIRECT),
            ),
            (SERIES,), HistorySubset(T0, T0 + 12 * 3600),
            WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, origin_stride_seconds=1800),
            horizons_seconds=(3600, 7200),
        )
        res = BacktestRunner(loader, forecaster_registry=reg).run(spec, run_id="cap-run")
        self.assertEqual([(r.model_alias, r.horizon_seconds) for r in res.results], [("persist", 3600), ("persist", 7200), ("capped_h1", 3600)])
        self.assertEqual(len(res.skipped_models), 1)
        self.assertEqual(res.skipped_models[0].model_alias, "capped_h1")
        self.assertEqual(res.skipped_models[0].horizon_seconds, 7200)
        self.assertEqual(res.skipped_models[0].reason, "exceeds 1h cap")


if __name__ == "__main__":
    unittest.main()
