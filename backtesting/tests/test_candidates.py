from __future__ import annotations

from datetime import datetime, timezone
import pathlib
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecasting import (
    ArtifactProvenance,
    CandidateRecord,
    CandidateRegistry,
    CandidateSeriesScore,
    GcsCandidateRegistryStore,
    InMemoryCandidateRegistryStore,
    LocalForecasterStore,
    PersistenceForecaster,
    SeriesRef,
    default_registry,
    evaluate_candidates,
)

from backtesting.candidates import (
    CandidatePublishSummary,
    extract_canonical_candidates,
    publish_candidates,
)
from backtesting.engine import BacktestRunResult, SavedArtifactRecord, SeriesModelResult
from backtesting.metrics import BacktestEvaluationSummary
from backtesting.runner import compute_spec_sha256
from backtesting.specs import (
    CalendarFilter,
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    WalkForwardPolicy,
)
from backtesting.tests.fixtures import SERIES, SERIES_HP, SERIES_NZ, T0, RecordingObjectStore

BUCKET = "gs://test-bucket/backtest-artifacts"
NOW = datetime(2025, 12, 10, 12, 0, tzinfo=timezone.utc)


def _summary(
    *,
    evaluated: int = 4032,
    abstained: int = 3,
    mean_pinball: float = 1.25,
    ref_mean: float = 100.0,
    baseline_pinball: float = 1.5,
) -> BacktestEvaluationSummary:
    return BacktestEvaluationSummary(
        total_slots=evaluated + abstained,
        evaluated_slots=evaluated,
        abstained_slots=abstained,
        covered_slots=evaluated - 1,
        missing_actual_slots=0,
        target_quantile=0.999,
        mean_pinball_kw=mean_pinball,
        reference_mean_actual_kw=ref_mean,
        mean_excess_kw=2.0,
        mean_shortfall_kw=0.1,
        max_shortfall_kw=0.5,
        mae_kw=2.0,
        rmse_kw=2.5,
        mean_bias_kw=1.9,
        baseline_pinball_kw=baseline_pinball,
    )


def _make_slice(
    alias: str,
    model_name: str,
    kind: ModelKind,
    series: SeriesRef,
    *,
    model_version: str = "1",
    horizon: int = 3600,
    quantile: float = 0.999,
    mean_pinball: float = 1.25,
    ref_mean: float = 100.0,
    saved_artifact: SavedArtifactRecord | None = None,
) -> SeriesModelResult:
    return SeriesModelResult(
        model_alias=alias,
        model_name=model_name,
        model_version=model_version,
        model_kind=kind,
        series=series,
        horizon_seconds=horizon,
        target_quantile=quantile,
        overall=_summary(mean_pinball=mean_pinball, ref_mean=ref_mean),
        saved_artifact=saved_artifact,
    )


def _make_run(
    models: tuple[ModelCandidateSpec, ...],
    results: tuple[SeriesModelResult, ...],
    *,
    mode: RunMode = RunMode.VERIFY,
    series: tuple[SeriesRef, ...] = (SERIES_HP, SERIES_NZ),
    calendar_filter: CalendarFilter | None = None,
    horizons: tuple[int, ...] = (3600,),
    quantiles: tuple[float, ...] = (0.999,),
    run_id: str = "run-canonical-1",
    completed_utc: int = T0 + 10 * 86400,
) -> BacktestRunResult:
    mc = MonteCarloSpec(T0, T0 + 7 * 86400, 3600, trials=2) if mode is RunMode.MONTE_CARLO else None
    spec = ExperimentSpec(
        name="cand_exp",
        mode=mode,
        models=models,
        series=series,
        subset=HistorySubset(T0, T0 + 7 * 86400, calendar_filter=calendar_filter),
        walk_forward=WalkForwardPolicy("expanding", initial_train_seconds=86400),
        horizons_seconds=horizons,
        target_quantiles=quantiles,
        monte_carlo=mc,
    )
    return BacktestRunResult(
        run_id=run_id,
        spec=spec,
        spec_sha256=compute_spec_sha256(spec),
        started_utc=completed_utc - 60,
        completed_utc=completed_utc,
        results=results,
    )


class ExtractCanonicalCandidatesTest(unittest.TestCase):
    def test_skips_monte_carlo_and_non_empty_calendar_filter(self) -> None:
        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        slices = (
            _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP),
            _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ),
        )
        mc_run = _make_run((cand,), slices, mode=RunMode.MONTE_CARLO)
        self.assertEqual(extract_canonical_candidates(mc_run), ())

        filtered_run = _make_run((cand,), slices, calendar_filter=CalendarFilter(months=(12,)))
        self.assertEqual(extract_canonical_candidates(filtered_run), ())

        empty_filter_run = _make_run((cand,), slices, calendar_filter=CalendarFilter())
        self.assertEqual(len(extract_canonical_candidates(empty_filter_run)), 1)

    def test_skips_partial_series_and_non_canonical_slices_and_extracts_canonical(self) -> None:
        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        partial = _make_run((cand,), (_make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP),), series=(SERIES_HP,))
        self.assertEqual(extract_canonical_candidates(partial), ())

        wrong_hq = _make_run(
            (cand,),
            (
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP, horizon=7200, quantile=0.99),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ, horizon=7200, quantile=0.99),
            ),
            horizons=(7200,),
            quantiles=(0.99,),
        )
        self.assertEqual(extract_canonical_candidates(wrong_hq), ())

        mixed = _make_run(
            (cand,),
            (
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP, horizon=3600, mean_pinball=0.5, ref_mean=50.0),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ, horizon=3600, mean_pinball=10.0, ref_mean=1000.0),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES, horizon=3600, mean_pinball=99.0, ref_mean=100.0),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP, horizon=7200, mean_pinball=5.0, ref_mean=50.0),
            ),
            series=(SERIES_HP, SERIES_NZ, SERIES),
            horizons=(3600, 7200),
        )
        records = extract_canonical_candidates(mixed)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.forecaster_id, "persist@1")
        self.assertEqual(rec.model_name, "persistence")
        self.assertEqual(rec.model_version, "1")
        self.assertIsNone(rec.artifact_id)
        self.assertEqual([s.series_id for s in rec.series_scores], ["heatpump/fleet_total", "nz_emi/total/NZ"])
        self.assertAlmostEqual(rec.scores_by_series["heatpump/fleet_total"].normalized_pinball_pct or 0.0, 1.0)
        self.assertAlmostEqual(rec.scores_by_series["nz_emi/total/NZ"].normalized_pinball_pct or 0.0, 1.0)

    def test_warmup_targets_optional_for_extraction_but_recorded_when_present(self) -> None:
        from forecasting.canonical import CanonicalSeriesTarget, PromotionRole

        warm_ref = SeriesRef("nz_emi", "region", "West Coast")
        targets = (
            CanonicalSeriesTarget(SERIES_HP, "HP", "HP"),
            CanonicalSeriesTarget(SERIES_NZ, "NZ", "NZ"),
            CanonicalSeriesTarget(warm_ref, "WC", "WC", promotion_role=PromotionRole.WARMUP),
        )
        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        gating_only = _make_run(
            (cand,),
            (_make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP), _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ)),
        )
        recs_no_warm = extract_canonical_candidates(gating_only, targets=targets)
        self.assertEqual([s.series_id for s in recs_no_warm[0].series_scores], ["heatpump/fleet_total", "nz_emi/total/NZ"])
        with_warm = _make_run(
            (cand,),
            (
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ),
                _make_slice("persist", "persistence", ModelKind.DIRECT, warm_ref),
            ),
            series=(SERIES_HP, SERIES_NZ, warm_ref),
        )
        recs_warm = extract_canonical_candidates(with_warm, targets=targets)
        self.assertEqual([s.series_id for s in recs_warm[0].series_scores], ["heatpump/fleet_total", warm_ref.canonical_id, "nz_emi/total/NZ"])

    def test_direct_model_scalar_params_and_skips_unrepresentable_params(self) -> None:
        good = ModelCandidateSpec(
            "sq_fast", "seasonal_quantile", ModelKind.DIRECT,
            params=(("half_life_days", 14.0), ("slot_window", 2), ("normalize_by_active_entities", True)),
        )
        bad_none = ModelCandidateSpec("sq_none", "seasonal_quantile", ModelKind.DIRECT, params=(("x", None),))
        bad_tuple = ModelCandidateSpec("sq_tup", "seasonal_quantile", ModelKind.DIRECT, params=(("bins", (1, 2)),))
        run = _make_run(
            (good, bad_none, bad_tuple),
            (
                _make_slice("sq_fast", "seasonal_quantile", ModelKind.DIRECT, SERIES_HP),
                _make_slice("sq_fast", "seasonal_quantile", ModelKind.DIRECT, SERIES_NZ),
                _make_slice("sq_none", "seasonal_quantile", ModelKind.DIRECT, SERIES_HP),
                _make_slice("sq_none", "seasonal_quantile", ModelKind.DIRECT, SERIES_NZ),
                _make_slice("sq_tup", "seasonal_quantile", ModelKind.DIRECT, SERIES_HP),
                _make_slice("sq_tup", "seasonal_quantile", ModelKind.DIRECT, SERIES_NZ),
            ),
        )
        records = extract_canonical_candidates(run)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].forecaster_id, "sq_fast@1")
        self.assertEqual(
            records[0].params_dict,
            {"half_life_days": 14.0, "normalize_by_active_entities": True, "slot_window": 2},
        )

    def test_artifact_and_trainable_shared_vs_split_artifacts(self) -> None:
        art_cand = ModelCandidateSpec("art_alias", "persistence", ModelKind.ARTIFACT, artifact_id="art-saved-1")
        tr_shared = ModelCandidateSpec("tr_shared", "quantile_margin", ModelKind.TRAINABLE)
        tr_split = ModelCandidateSpec("tr_split", "quantile_margin", ModelKind.TRAINABLE)
        tr_unsaved = ModelCandidateSpec("tr_unsaved", "quantile_margin", ModelKind.TRAINABLE)

        shared_rec = SavedArtifactRecord(
            "tr_shared", "heatpump/fleet_total,nz_emi/total/NZ", 3600, 0.999,
            "joint-art-1", T0 + 7 * 86400 - 300, gcs_uri=f"{BUCKET}/joint-art-1",
        )
        split_hp = SavedArtifactRecord("tr_split", "heatpump/fleet_total", 3600, 0.999, "art-hp-only", T0 + 3600)
        split_nz = SavedArtifactRecord("tr_split", "nz_emi/total/NZ", 3600, 0.999, "art-nz-only", T0 + 3600)

        run = _make_run(
            (art_cand, tr_shared, tr_split, tr_unsaved),
            (
                _make_slice("art_alias", "persistence", ModelKind.ARTIFACT, SERIES_HP),
                _make_slice("art_alias", "persistence", ModelKind.ARTIFACT, SERIES_NZ),
                _make_slice("tr_shared", "quantile_margin", ModelKind.TRAINABLE, SERIES_HP, saved_artifact=shared_rec),
                _make_slice("tr_shared", "quantile_margin", ModelKind.TRAINABLE, SERIES_NZ, saved_artifact=shared_rec),
                _make_slice("tr_split", "quantile_margin", ModelKind.TRAINABLE, SERIES_HP, saved_artifact=split_hp),
                _make_slice("tr_split", "quantile_margin", ModelKind.TRAINABLE, SERIES_NZ, saved_artifact=split_nz),
                _make_slice("tr_unsaved", "quantile_margin", ModelKind.TRAINABLE, SERIES_HP, saved_artifact=None),
                _make_slice("tr_unsaved", "quantile_margin", ModelKind.TRAINABLE, SERIES_NZ, saved_artifact=None),
            ),
            mode=RunMode.TRAIN_AND_VERIFY,
        )
        records = extract_canonical_candidates(run, artifact_bucket_uri=BUCKET)
        self.assertEqual([r.forecaster_id for r in records], ["art_alias@1", "tr_shared@1"])
        self.assertEqual(records[0].artifact_id, "art-saved-1")
        self.assertEqual(records[0].artifact_gcs_uri, f"{BUCKET}/art-saved-1")
        self.assertEqual(records[0].params, ())
        self.assertEqual(records[1].artifact_id, "joint-art-1")
        self.assertEqual(records[1].artifact_gcs_uri, f"{BUCKET}/joint-art-1")
        self.assertEqual(records[1].params, ())


class PublishCandidatesTest(unittest.TestCase):
    def test_publish_skips_without_touching_store_when_no_canonical_candidates(self) -> None:
        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        partial = _make_run((cand,), (_make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP),), series=(SERIES_HP,))
        obj_store = RecordingObjectStore()
        gcs_store = GcsCandidateRegistryStore(obj_store, BUCKET)

        summary = publish_candidates(partial, gcs_store, FakeClock(NOW), artifact_bucket_uri=BUCKET, object_store=obj_store)
        self.assertEqual(
            summary,
            CandidatePublishSummary(
                extracted_count=0,
                published_count=0,
                registry_size=0,
                skipped=True,
                skip_reason="no_canonical_candidates",
            ),
        )
        self.assertEqual(obj_store.calls, [])
        self.assertIsNone(gcs_store.load())

    def test_publish_preserves_existing_candidates_and_syncs_missing_local_artifact(self) -> None:
        prior = CandidateRecord(
            forecaster_id="seasonal_quantile@1",
            model_name="seasonal_quantile",
            model_version="1",
            params=(),
            artifact_id=None,
            artifact_gcs_uri=None,
            horizon_seconds=3600,
            target_quantile=0.999,
            run_id="prior-run",
            run_mode="verify",
            spec_sha256="a" * 64,
            subset_start_utc=T0,
            subset_end_utc=T0 + 7 * 86400,
            evaluated_at_utc=T0 + 8 * 86400,
            series_scores=(
                CandidateSeriesScore("heatpump/fleet_total", 300, 300, 1.5, 0.0),
                CandidateSeriesScore("nz_emi/total/NZ", 300, 300, 1.2, 0.0),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            art_store = LocalForecasterStore(pathlib.Path(tmp) / "artifacts", default_registry())
            prov = ArtifactProvenance("art-local-1", (SERIES_HP, SERIES_NZ), T0, 3600, 0.999, T0)
            art_store.save(PersistenceForecaster(), prov)

            obj_store = RecordingObjectStore()
            gcs_store = GcsCandidateRegistryStore(obj_store, BUCKET)
            gcs_store.save(CandidateRegistry(updated_at_utc=T0 + 8 * 86400, candidates=(prior,)))
            obj_store.calls.clear()

            art_cand = ModelCandidateSpec("art_local", "persistence", ModelKind.ARTIFACT, artifact_id="art-local-1")
            run = _make_run(
                (art_cand,),
                (
                    _make_slice("art_local", "persistence", ModelKind.ARTIFACT, SERIES_HP),
                    _make_slice("art_local", "persistence", ModelKind.ARTIFACT, SERIES_NZ),
                ),
            )
            summary = publish_candidates(
                run, gcs_store, FakeClock(NOW), forecaster_store=art_store, object_store=obj_store,
            )
            self.assertFalse(summary.skipped)
            self.assertEqual(summary.extracted_count, 1)
            self.assertEqual(summary.published_count, 1)
            self.assertEqual(summary.registry_size, 2)
            self.assertEqual(summary.synced_artifact_ids, ("art-local-1",))
            self.assertEqual(summary.registry_uri, f"{BUCKET}/candidates.json")
            self.assertIn(f"{BUCKET}/art-local-1/manifest.json", obj_store.objects)
            self.assertIn(f"{BUCKET}/art-local-1/payload.bin", obj_store.objects)

            loaded = gcs_store.load()
            assert loaded is not None
            self.assertEqual(len(loaded.candidates), 2)
            self.assertEqual({c.forecaster_id for c in loaded.candidates}, {"seasonal_quantile@1", "art_local@1"})

            obj_store.calls.clear()
            summary2 = publish_candidates(
                run, gcs_store, FakeClock(NOW), forecaster_store=art_store, object_store=obj_store,
            )
            self.assertEqual(summary2.synced_artifact_ids, ())
            self.assertFalse(any(op == "rsync" for op, _, _ in obj_store.calls))

    def test_publish_works_with_in_memory_store_and_validates_inputs(self) -> None:
        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        run = _make_run(
            (cand,),
            (
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ),
            ),
        )
        mem = InMemoryCandidateRegistryStore()
        summary = publish_candidates(run, mem, FakeClock(NOW))
        self.assertEqual(summary.published_count, 1)
        self.assertEqual(summary.registry_size, 1)
        self.assertEqual(summary.to_dict()["published_count"], 1)
        loaded = mem.load()
        assert loaded is not None
        self.assertEqual(loaded.candidates[0].forecaster_id, "persist@1")
        evals = evaluate_candidates(loaded, default_registry(), now_utc=int(NOW.timestamp()))
        self.assertEqual(len(evals), 1)
        self.assertTrue(evals[0].eligible, evals[0].reasons)

        with self.assertRaises(TypeError):
            extract_canonical_candidates("not-a-run")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            publish_candidates(run, "not-a-store", FakeClock(NOW))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            publish_candidates(run, mem, "not-a-clock")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CandidatePublishSummary(1, 0, 0, skipped=False, registry_uri=BUCKET)
        with self.assertRaises(ValueError):
            CandidatePublishSummary(0, 1, 1, skipped=True, skip_reason="x")
        with self.assertRaises(ValueError):
            CandidatePublishSummary(0, 0, 0, skipped=True, skip_reason="")
        with self.assertRaises(ValueError):
            extract_canonical_candidates(run, targets=())
        with self.assertRaises(ValueError):
            extract_canonical_candidates(run, target_quantile=1.0)


    def test_publish_extracts_all_canonical_horizons_present_in_run(self) -> None:
        from forecasting import HORIZON_1M_SECONDS, HORIZON_1W_SECONDS

        cand = ModelCandidateSpec("persist", "persistence", ModelKind.DIRECT)
        run = _make_run(
            (cand,),
            (
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP, horizon=HORIZON_1W_SECONDS),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ, horizon=HORIZON_1W_SECONDS),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_HP, horizon=HORIZON_1M_SECONDS),
                _make_slice("persist", "persistence", ModelKind.DIRECT, SERIES_NZ, horizon=HORIZON_1M_SECONDS),
            ),
            horizons=(HORIZON_1W_SECONDS, HORIZON_1M_SECONDS),
        )
        mem = InMemoryCandidateRegistryStore()
        summary = publish_candidates(run, mem, FakeClock(NOW))
        self.assertFalse(summary.skipped)
        self.assertEqual(summary.published_count, 2)
        loaded = mem.load()
        assert loaded is not None
        self.assertEqual({c.horizon_seconds for c in loaded.candidates}, {HORIZON_1W_SECONDS, HORIZON_1M_SECONDS})


if __name__ == "__main__":
    unittest.main()
