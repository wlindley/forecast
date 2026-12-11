"""Boundary tests for `backtesting.runner` (`BacktestRunner`, checkpoints, locking, CSV/JSON export)."""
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
    InMemoryCheckpointStore,
    RunLock,
)
from backtesting.engine import BacktestRunResult
from backtesting.runner import PREDICTION_CSV_COLUMNS, BacktestRunner, compute_spec_sha256
from backtesting.specs import (
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    RunMode,
    WalkForwardPolicy,
)
from backtesting.staging import StagingConfig
from backtesting.tests.fixtures import (
    SERIES,
    T0,
    QuantileMarginForecaster,
    RecordingObjectStore,
    build_test_registry,
    make_diurnal_loader,
)


class VerifyAndTrainRunnerTest(unittest.TestCase):
    def test_verify_mode_persistence_artifact_and_future_artifact_rejection(self) -> None:
        loader = make_diurnal_loader(T0, steps=120)
        reg = build_test_registry()
        store = InMemoryForecasterStore(reg)
        store.save(QuantileMarginForecaster(12.0), ArtifactProvenance("art-v1", SERIES, T0 + 3600, 3600, 0.999, T0))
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

        # Future-trained artifact fails fast
        store.save(QuantileMarginForecaster(12.0), ArtifactProvenance("art-fut", SERIES, T0 + 6 * 3600, 3600, 0.999, T0))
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
            # N folds + 1 final fit strictly respecting zero-lookahead
            self.assertEqual(len(fit_log), len(item.folds) + 1)
            for fold, (as_of, min_ts, max_ts, _) in zip(item.folds, fit_log[:-1], strict=True):
                self.assertEqual(as_of, fold.train_as_of_utc)
                self.assertGreaterEqual(min_ts, fold.train_start_utc)
                self.assertLessEqual(max_ts, fold.train_as_of_utc)
            self.assertEqual(fit_log[-1][0], spec.subset.end_utc - INTERVAL_SECONDS)
            self.assertIsNotNone(item.overall.pinball_skill_score)
            self.assertIsNotNone(item.overall.fallback_pinball_kw)

            # Saved artifact, provenance tags, identical reload predictions, and GCS rsync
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
                loader.load_context(SERIES, spec.subset.end_utc - INTERVAL_SECONDS, trainable_ref.train_history),
                horizon_seconds=3600, target_quantile=0.999,
            )
            ctx = loader.load_context(SERIES, spec.subset.end_utc - INTERVAL_SECONDS, loaded.forecaster.spec.history)
            req = ForecastRequest(spec.subset.end_utc - INTERVAL_SECONDS, 3600, 0.999)
            self.assertEqual(loaded.forecaster.predict(ctx, req), ref_fc.predict(ctx, req))

            # Validate run_result.json and predictions.csv on disk
            result_json = out_dir / "run_result.json"
            preds_csv = out_dir / "predictions.csv"
            self.assertTrue(result_json.is_file())
            self.assertTrue(preds_csv.is_file())
            self.assertEqual(res.predictions_path, str(preds_csv))
            loaded_res = BacktestRunResult.from_dict(json.loads(result_json.read_text(encoding="utf-8")))
            self.assertEqual(loaded_res.to_dict(), res.to_dict())
            self.assertEqual(loaded_res.results, res.results)
            with preds_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(tuple(rows[0]), PREDICTION_CSV_COLUMNS)
            self.assertEqual(len(rows) - 1, item.overall.total_slots)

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


if __name__ == "__main__":
    unittest.main()
