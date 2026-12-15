from __future__ import annotations

from datetime import datetime, timezone
import json
import pathlib
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting import (
    ArtifactProvenance,
    EvaluatedSlot,
    ForecastRequest,
    InMemoryForecasterStore,
    LocalForecasterStore,
)

from backtesting.engine import (
    BacktestRunResult,
    FoldResult,
    FoldUnitRecord,
    SavedArtifactRecord,
    SeriesModelResult,
    TrialUnitRecord,
    _format_progress_line,
    build_artifact_id,
    fit_and_save_final_model,
    merge_evaluation_summaries,
    run_monte_carlo_candidate,
    run_walk_forward_candidate,
    run_walk_forward_joint_trainable,
)
from backtesting.metrics import (
    ComputeCost,
    aggregate_trial_summaries,
    default_metric_registry,
    summarize_backtest_slots,
)
from backtesting.specs import (
    CalendarFilter,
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
    BatchedQuantileMarginForecaster,
    MaxPredMetric,
    QuantileMarginForecaster,
    RecordingObjectStore,
    build_test_registry,
    make_diurnal_loader,
    make_multi_series_loader,
)


class ResultModelsAndMergeTest(unittest.TestCase):
    def test_result_models_round_trip_and_validation(self) -> None:
        slots = (
            EvaluatedSlot(T0 + 3600, T0, 100.0, 110.0, quantile=0.999),
            EvaluatedSlot(T0 + 3900, T0 + 300, 105.0, 102.0, quantile=0.999),
        )
        summary = summarize_backtest_slots(slots, compute=ComputeCost(0.1, 0.2, 32.0))
        fold = FoldResult(0, T0, T0 + 3600, T0 + 7200, T0 + 10800, summary)
        self.assertEqual(FoldResult.from_dict(json.loads(json.dumps(fold.to_dict()))), fold)
        saved = SavedArtifactRecord("m1", SERIES.canonical_id, 3600, 0.999, "art-1", T0 + 3600, "gs://b/p/art-1")
        self.assertEqual(SavedArtifactRecord.from_dict(json.loads(json.dumps(saved.to_dict()))), saved)
        mc_dist = aggregate_trial_summaries((summary,))
        res = SeriesModelResult("m1", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, summary, (fold,), mc_dist, saved)
        self.assertEqual(SeriesModelResult.from_dict(json.loads(json.dumps(res.to_dict()))), res)
        spec = ExperimentSpec(
            "demo", RunMode.VERIFY, (ModelCandidateSpec("p", "persistence", ModelKind.DIRECT),),
            (SERIES,), HistorySubset(T0, T0 + 14400), WalkForwardPolicy("expanding", 3600),
        )
        run = BacktestRunResult("run-1", spec, "a" * 64, T0, T0 + 10, (res,), "/tmp/predictions.csv")
        self.assertEqual(BacktestRunResult.from_dict(json.loads(json.dumps(run.to_dict()))), run)
        fold_unit = FoldUnitRecord(fold, "1", 2, 2)
        self.assertEqual(FoldUnitRecord.from_dict(fold_unit.to_dict()), fold_unit)
        trial_unit = TrialUnitRecord(0, summary, "1", 2, 2)
        self.assertEqual(TrialUnitRecord.from_dict(trial_unit.to_dict()), trial_unit)
        with self.assertRaises(ValueError):
            SavedArtifactRecord("m1", SERIES.canonical_id, 3600, 0.999, "art-1", T0, "https://not-gcs")
        with self.assertRaises(ValueError):
            FoldResult(0, T0 + 3600, T0, T0 + 7200, T0 + 10800, summary)
        with self.assertRaises(ValueError):
            BacktestRunResult("run-1", spec, "a" * 64, T0 + 10, T0, (res,))

    def test_build_artifact_id_and_merge_evaluation_summaries_parity(self) -> None:
        aid1 = build_artifact_id("bt", "ridge", "nz_emi/network/VECTOR", 3600, 0.999)
        aid2 = build_artifact_id("bt", "ridge", "nz_emi_network_VECTOR", 3600, 0.999)
        self.assertNotEqual(aid1, aid2)
        joint_ab = build_artifact_id("bt", "ridge", ("heatpump/fleet_total", "nz_emi/total/NZ"), 3600, 0.999)
        joint_ba = build_artifact_id("bt", "ridge", ("nz_emi/total/NZ", "heatpump/fleet_total"), 3600, 0.999)
        self.assertEqual(joint_ab, joint_ba)
        self.assertIn("-joint2-", joint_ab)
        self.assertLessEqual(len(build_artifact_id("p" * 60, "m" * 60, "s" * 90, 3600, 0.999)), 128)
        with self.assertRaises(ValueError):
            build_artifact_id("bt", "ridge", (), 3600, 0.999)
        with self.assertRaises(ValueError):
            build_artifact_id("bt", "ridge", ("a", "a"), 3600, 0.999)
        s1 = (EvaluatedSlot(T0 + 3600, T0, 100.0, 110.0), EvaluatedSlot(T0 + 3900, T0 + 300, 120.0, None))
        s2 = (EvaluatedSlot(T0 + 7200, T0 + 3600, 90.0, 80.0), EvaluatedSlot(T0 + 7500, T0 + 3900, 110.0, 115.0))
        b1 = (EvaluatedSlot(T0 + 3600, T0, 100.0, 95.0), EvaluatedSlot(T0 + 3900, T0 + 300, 120.0, 100.0))
        b2 = (EvaluatedSlot(T0 + 7200, T0 + 3600, 90.0, 92.0), EvaluatedSlot(T0 + 7500, T0 + 3900, 110.0, 105.0))
        sum1 = summarize_backtest_slots(s1, baseline_slots=b1, compute=ComputeCost(1.0, 0.2, 40.0))
        sum2 = summarize_backtest_slots(s2, baseline_slots=b2, compute=ComputeCost(0.5, 0.3, 64.0))
        expected = summarize_backtest_slots(s1 + s2, baseline_slots=b1 + b2, compute=ComputeCost(1.5, 0.5, 64.0))
        merged = merge_evaluation_summaries((sum1, sum2), baseline_counts=(2, 2), fallback_counts=(2, 2))
        self.assertAlmostEqual(merged.mean_pinball_kw or 0.0, expected.mean_pinball_kw or 0.0, places=12)
        self.assertAlmostEqual(merged.rmse_kw or 0.0, expected.rmse_kw or 0.0, places=12)
        self.assertAlmostEqual(merged.baseline_pinball_kw or 0.0, expected.baseline_pinball_kw or 0.0, places=12)
        self.assertAlmostEqual(merged.fallback_pinball_kw or 0.0, expected.fallback_pinball_kw or 0.0, places=12)
        self.assertEqual(merged.compute, expected.compute)
        with self.assertRaises(ValueError):
            merge_evaluation_summaries(())
        with self.assertRaises(ValueError):
            merge_evaluation_summaries((sum1, summarize_backtest_slots(s2, target_quantile=0.95)))
        with self.assertRaises(ValueError):
            SeriesModelResult("m1", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, sum1, folds=(FoldResult(1, T0, T0 + 3600, T0 + 7200, T0 + 10800, sum1), FoldResult(1, T0, T0 + 3600, T0 + 7200, T0 + 10800, sum1)))


class WalkForwardAndSaveTest(unittest.TestCase):
    def test_direct_and_artifact_verify_with_future_artifact_rejection(self) -> None:
        loader = make_diurnal_loader(T0, steps=120)
        reg = build_test_registry()
        store = InMemoryForecasterStore(reg)
        subset = HistorySubset(T0, T0 + 10 * 3600)
        policy = WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800)

        direct_cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        direct_res = run_walk_forward_candidate(
            direct_cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
            forecaster_registry=reg, staging_config=StagingConfig(chunk_seconds=2 * 3600),
        )
        self.assertEqual(len(direct_res.folds), 3)
        self.assertGreater(direct_res.overall.evaluated_slots, 0)
        self.assertAlmostEqual(direct_res.overall.pinball_skill_score or 0.0, 0.0, places=12)
        self.assertGreater(direct_res.overall.compute.peak_rss_mb or 0.0, 0.0)

        valid_art = ArtifactProvenance("art-ok", (SERIES,), T0 + 3 * 3600 - INTERVAL_SECONDS, 3600, 0.999, T0)
        store.save(QuantileMarginForecaster(15.0), valid_art)
        art_cand = ModelCandidateSpec("saved_ok", "quantile_margin", ModelKind.ARTIFACT, artifact_id="art-ok")
        art_res = run_walk_forward_candidate(
            art_cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
            forecaster_registry=reg, forecaster_store=store,
        )
        self.assertGreater(art_res.overall.pinball_skill_score or -1.0, 0.0)

        future_art = ArtifactProvenance("art-future", (SERIES,), T0 + 5 * 3600, 3600, 0.999, T0)
        store.save(QuantileMarginForecaster(15.0), future_art)
        future_cand = ModelCandidateSpec("saved_bad", "quantile_margin", ModelKind.ARTIFACT, artifact_id="art-future")
        with self.assertRaisesRegex(ValueError, "Lookahead violation"):
            run_walk_forward_candidate(
                future_cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
                forecaster_registry=reg, forecaster_store=store,
            )
        with self.assertRaisesRegex(ValueError, "forecaster_store"):
            run_walk_forward_candidate(
                art_cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
                forecaster_registry=reg, forecaster_store=None,
            )
        wrong_name_cand = ModelCandidateSpec("wrong_name", "persistence", ModelKind.ARTIFACT, artifact_id="art-ok")
        with self.assertRaisesRegex(ValueError, "model_name"):
            run_walk_forward_candidate(
                wrong_name_cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
                forecaster_registry=reg, forecaster_store=store,
            )
        peak_subset = HistorySubset(T0, T0 + 10 * 3600, calendar_filter=CalendarFilter(top_peak_days=2))
        peak_res = run_walk_forward_candidate(
            direct_cand, SERIES, peak_subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
            forecaster_registry=reg,
        )
        self.assertGreater(peak_res.overall.evaluated_slots, 0)

    def test_trainable_zero_lookahead_sliding_clamping_fallback_and_final_save_gcs(self) -> None:
        loader = make_diurnal_loader(T0, steps=144)
        fit_log: list[tuple[int, int, int, int]] = []
        reg = build_test_registry(fit_log=fit_log)
        metric_reg = default_metric_registry()
        metric_reg.register(MaxPredMetric())
        subset = HistorySubset(T0, T0 + 12 * 3600)
        policy = WalkForwardPolicy("sliding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800)
        cand = ModelCandidateSpec(
            "qm", "quantile_margin", ModelKind.TRAINABLE,
            params=(("lookback_seconds", 10 * 3600), ("scale", 0.5), ("abstain_mod", 5)),
        )
        res = run_walk_forward_candidate(
            cand, SERIES, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
            forecaster_registry=reg, metric_registry=metric_reg, include_persistence_baseline=True,
        )
        self.assertEqual(len(fit_log), len(res.folds))
        for fold, (as_of, min_ts, max_ts, _) in zip(res.folds, fit_log, strict=True):
            self.assertEqual(as_of, fold.train_as_of_utc)
            self.assertGreaterEqual(min_ts, fold.train_start_utc)
            self.assertLessEqual(max_ts, fold.train_as_of_utc)
        self.assertGreater(res.overall.abstained_slots, 0)
        self.assertIsNotNone(res.overall.fallback_pinball_kw)
        self.assertIsNotNone(res.overall.baseline_pinball_kw)
        self.assertIn("max_pred_kw", res.overall.custom_metrics_dict)

        with tempfile.TemporaryDirectory() as tmp:
            store = LocalForecasterStore(pathlib.Path(tmp) / "artifacts", reg)
            gcs = RecordingObjectStore()
            clock = FakeClock(datetime(2025, 12, 2, 12, 0, tzinfo=timezone.utc))
            saved = fit_and_save_final_model(
                cand, (SERIES,), subset, loader, store, run_id="run-tv-1", horizon_seconds=3600,
                target_quantile=0.999, overall_summaries=(res.overall,), forecaster_registry=reg,
                save_artifact_prefix="tv", object_store=gcs, artifact_bucket_uri="gs://my-bucket/backtest-artifacts",
                clock=clock,
            )
            self.assertEqual(saved.trained_as_of_utc, subset.end_utc - INTERVAL_SECONDS)
            self.assertEqual(saved.gcs_uri, f"gs://my-bucket/backtest-artifacts/{saved.artifact_id}")
            self.assertEqual(len(gcs.calls), 1)
            self.assertEqual(gcs.calls[0][0], "rsync")
            self.assertIn(f"{saved.gcs_uri}/manifest.json", gcs.objects)
            self.assertIn(f"{saved.gcs_uri}/payload.bin", gcs.objects)
            loaded = store.load(saved.artifact_id)
            tags = loaded.manifest.tags_dict
            for key in ("run_id", "model_alias", "series_count", "mean_pinball_kw", "coverage_pct", "subset_start_utc", "subset_end_utc"):
                self.assertIn(key, tags)
            self.assertEqual(tags["run_id"], "run-tv-1")
            ctx = loader.load_context(SERIES, subset.end_utc - INTERVAL_SECONDS, loaded.forecaster.spec.history)
            req = ForecastRequest(subset.end_utc - INTERVAL_SECONDS, 3600, 0.999)
            self.assertIsNotNone(loaded.forecaster.predict(ctx, req))

            with self.assertRaises(ValueError):
                fit_and_save_final_model(
                    ModelCandidateSpec("p", "persistence", ModelKind.DIRECT), (SERIES,), subset, loader, store,
                    run_id="r", horizon_seconds=3600, target_quantile=0.999, overall_summaries=(res.overall,),
                )
            with self.assertRaises(ValueError):
                fit_and_save_final_model(
                    cand, (SERIES,), subset, loader, store, run_id="r", horizon_seconds=3600, target_quantile=0.999,
                    overall_summaries=(), forecaster_registry=reg,
                )
            with self.assertRaises(ValueError):
                fit_and_save_final_model(
                    cand, (SERIES,), subset, loader, store, run_id="r", horizon_seconds=3600, target_quantile=0.999,
                    overall_summaries=(res.overall,), forecaster_registry=reg, object_store=gcs, artifact_bucket_uri=None,
                )
            with self.assertRaises(TypeError):
                fit_and_save_final_model(
                    cand, (SERIES,), subset, loader, InMemoryForecasterStore(reg), run_id="r", horizon_seconds=3600,
                    target_quantile=0.999, overall_summaries=(res.overall,), forecaster_registry=reg,
                    object_store=gcs, artifact_bucket_uri="gs://my-bucket/backtest-artifacts",
                )

    def test_joint_trainable_walk_forward_and_single_final_artifact_for_two_series(self) -> None:
        loader = make_multi_series_loader(T0, steps=144)
        fit_log: list[tuple[int, int, int, int]] = []
        fit_series: list[tuple[str, ...]] = []
        reg = build_test_registry(fit_log=fit_log, fit_series_log=fit_series)
        subset = HistorySubset(T0, T0 + 12 * 3600)
        policy = WalkForwardPolicy("sliding", initial_train_seconds=3 * 3600, refit_cadence_seconds=2 * 3600, origin_stride_seconds=1800)
        cand = ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("lookback_seconds", 10 * 3600), ("scale", 0.5)))

        results = run_walk_forward_joint_trainable(
            cand, (SERIES_HP, SERIES_NZ), subset, policy, loader,
            horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg,
        )
        self.assertEqual(len(results), 2)
        res_hp, res_nz = results
        self.assertEqual((res_hp.series, res_nz.series), (SERIES_HP, SERIES_NZ))
        self.assertEqual(len(fit_log), len(res_hp.folds))
        self.assertTrue(all(s == (SERIES_HP.canonical_id, SERIES_NZ.canonical_id) for s in fit_series))
        for fold, (as_of, min_ts, max_ts, _) in zip(res_hp.folds, fit_log, strict=True):
            self.assertEqual(as_of, fold.train_as_of_utc)
            self.assertGreaterEqual(min_ts, fold.train_start_utc)
            self.assertLessEqual(max_ts, fold.train_as_of_utc)

        with tempfile.TemporaryDirectory() as tmp:
            store = LocalForecasterStore(pathlib.Path(tmp) / "artifacts", reg)
            gcs = RecordingObjectStore()
            saved = fit_and_save_final_model(
                cand, (SERIES_HP, SERIES_NZ), subset, loader, store, run_id="joint-run-1",
                horizon_seconds=3600, target_quantile=0.999, overall_summaries=(res_hp.overall, res_nz.overall),
                forecaster_registry=reg, save_artifact_prefix="joint", object_store=gcs,
                artifact_bucket_uri="gs://my-bucket/backtest-artifacts",
            )
            self.assertIn("-joint2-", saved.artifact_id)
            self.assertEqual(saved.series_id, f"{SERIES_HP.canonical_id},{SERIES_NZ.canonical_id}")
            self.assertEqual(len(gcs.calls), 1)
            loaded = store.load(saved.artifact_id)
            self.assertEqual(loaded.manifest.series, (SERIES_HP, SERIES_NZ))
            self.assertEqual(loaded.manifest.tags_dict["series_count"], "2")
            as_of = subset.end_utc - INTERVAL_SECONDS
            req = ForecastRequest(as_of, 3600, 0.999)
            fc_hp = loaded.forecaster.predict(loader.load_context(SERIES_HP, as_of, loaded.forecaster.spec.history), req)
            fc_nz = loaded.forecaster.predict(loader.load_context(SERIES_NZ, as_of, loaded.forecaster.spec.history), req)
            assert fc_hp is not None and fc_nz is not None
            self.assertLess(fc_hp.predicted_kw, 100.0)
            self.assertGreater(fc_nz.predicted_kw, 4000.0)

        with self.assertRaises(ValueError):
            run_walk_forward_joint_trainable(
                ModelCandidateSpec("p", "persistence", ModelKind.DIRECT), (SERIES_HP, SERIES_NZ),
                subset, policy, loader, horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg,
            )


class MonteCarloEngineTest(unittest.TestCase):
    def test_monte_carlo_eval_on_synthetic_is_deterministic_and_leak_free(self) -> None:
        cal_end = T0 + 2 * 86400
        loader = make_diurnal_loader(T0, steps=2 * 288)
        fit_log_a: list[tuple[int, int, int, int]] = []
        reg_a = build_test_registry(fit_log=fit_log_a)
        cand = ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.3),))
        subset = HistorySubset(T0, cal_end, calendar_filter=CalendarFilter(pacific_hours=(0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17)))
        policy = WalkForwardPolicy("expanding", initial_train_seconds=86400, origin_stride_seconds=3600)
        mc = MonteCarloSpec(
            T0, cal_end, duration_seconds=24 * 3600, generator="empirical_copula", trials=3,
            seed_base=100, train_on_synthetic=False, stress=StressConfig(residual_scale=1.2, upper_tail_boost=1.25),
        )
        res_a = run_monte_carlo_candidate(
            cand, SERIES, mc, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg_a
        )
        self.assertEqual(len(fit_log_a), 1)
        self.assertEqual(fit_log_a[0][0], cal_end - INTERVAL_SECONDS)
        self.assertLessEqual(fit_log_a[0][2], cal_end - INTERVAL_SECONDS)
        self.assertEqual(res_a.folds, ())
        self.assertIsNotNone(res_a.monte_carlo)
        assert res_a.monte_carlo is not None
        self.assertEqual(res_a.monte_carlo.trial_count, 3)
        self.assertEqual(res_a.monte_carlo.mean_pinball_kw.n_valid, 3)
        self.assertIsNotNone(res_a.overall.baseline_pinball_kw)

        res_b = run_monte_carlo_candidate(
            cand, SERIES, mc, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999,
            forecaster_registry=build_test_registry(),
        )
        self.assertEqual(res_a.monte_carlo, res_b.monte_carlo)
        self.assertAlmostEqual(res_a.overall.mean_pinball_kw or 0.0, res_b.overall.mean_pinball_kw or 0.0, places=12)

    def test_monte_carlo_train_on_synthetic_and_error_guards(self) -> None:
        cal_end = T0 + 2 * 86400
        loader = make_diurnal_loader(T0, steps=2 * 288)
        fit_log: list[tuple[int, int, int, int]] = []
        reg = build_test_registry(fit_log=fit_log)
        cand = ModelCandidateSpec("qm", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.4),))
        subset = HistorySubset(T0, cal_end)
        policy = WalkForwardPolicy("expanding", initial_train_seconds=4 * 3600, refit_cadence_seconds=4 * 3600, origin_stride_seconds=3600)
        mc = MonteCarloSpec(
            T0, cal_end, duration_seconds=12 * 3600, generator="empirical_copula",
            trials=2, seed_base=7, train_on_synthetic=True,
        )
        res = run_monte_carlo_candidate(
            cand, SERIES, mc, subset, policy, loader, horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg
        )
        self.assertEqual(len(fit_log), 4)
        for as_of, min_ts, max_ts, _ in fit_log:
            self.assertGreaterEqual(min_ts, cal_end)
            self.assertLessEqual(max_ts, as_of)
        assert res.monte_carlo is not None
        self.assertEqual(res.monte_carlo.trial_count, 2)
        self.assertIsNotNone(res.overall.baseline_pinball_kw)

        short_mc = MonteCarloSpec(T0, cal_end, duration_seconds=3600, generator="empirical_copula", trials=1, train_on_synthetic=False)
        with self.assertRaisesRegex(ValueError, "must exceed horizon_seconds"):
            run_monte_carlo_candidate(
                ModelCandidateSpec("p", "persistence", ModelKind.DIRECT), SERIES, short_mc, subset, policy, loader,
                horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg,
            )
        store = InMemoryForecasterStore(reg)
        store.save(QuantileMarginForecaster(5.0), ArtifactProvenance("fut", (SERIES,), cal_end + 3600, 3600, 0.999, T0))
        with self.assertRaisesRegex(ValueError, "Lookahead violation"):
            run_monte_carlo_candidate(
                ModelCandidateSpec("a", "quantile_margin", ModelKind.ARTIFACT, artifact_id="fut"), SERIES,
                MonteCarloSpec(T0, cal_end, duration_seconds=6 * 3600, generator="empirical_copula", trials=1, train_on_synthetic=False),
                subset, policy, loader, horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg, forecaster_store=store,
            )

    def test_batched_evaluation_parity_and_progress_formatting(self) -> None:
        loader = make_diurnal_loader(T0, steps=120)
        subset = HistorySubset(T0, T0 + 10 * 3600)
        policy = WalkForwardPolicy("expanding", initial_train_seconds=3 * 3600, origin_stride_seconds=1800)
        batch_sizes: list[int] = []
        reg = build_test_registry()
        single_fc = QuantileMarginForecaster(5.0)
        batched_fc = BatchedQuantileMarginForecaster(5.0, batch_size=4, batch_sizes_log=batch_sizes)
        reg.register(single_fc.spec, lambda _p: single_fc)
        res_single = run_walk_forward_candidate(
            ModelCandidateSpec("s", "quantile_margin", ModelKind.DIRECT), SERIES, subset, policy, loader,
            horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg,
        )
        reg_b = build_test_registry()
        reg_b.register(batched_fc.spec, lambda _p: batched_fc)
        res_batched = run_walk_forward_candidate(
            ModelCandidateSpec("b", "quantile_margin", ModelKind.DIRECT), SERIES, subset, policy, loader,
            horizon_seconds=3600, target_quantile=0.999, forecaster_registry=reg_b,
        )
        self.assertGreater(len(batch_sizes), 0)
        self.assertTrue(all(1 <= sz <= 4 for sz in batch_sizes))
        self.assertAlmostEqual(res_batched.overall.mean_pinball_kw or 0.0, res_single.overall.mean_pinball_kw or 0.0, places=12)
        self.assertEqual(res_batched.overall.evaluated_slots, res_single.overall.evaluated_slots)
        self.assertIn("25.0%", _format_progress_line("m", "s", 10, 40, 30.0))
        self.assertIn("1.5m remaining", _format_progress_line("m", "s", 10, 40, 30.0))
        self.assertIn("1.0h elapsed", _format_progress_line("m", "s", 1, 2, 3600.0))


if __name__ == "__main__":
    unittest.main()
