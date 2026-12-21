from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting import (
    ArtifactProvenance,
    CovariatePoint,
    Forecaster,
    ForecasterRegistry,
    ForecasterSpec,
    Forecast,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemoryForecasterStore,
    InMemorySeriesData,
    LocalForecasterStore,
    PersistenceForecaster,
    SeriesRef,
)

from backtesting.runner import BacktestRunner
from backtesting.slice_bundle import (
    MANIFEST_FILENAME,
    SERIES_FILENAME,
    SLICE_SCHEMA_VERSION,
    SliceBundleManifest,
    bundle_artifacts_dir,
    compute_required_export_window,
    export_slice_bundle,
    load_slice_bundle,
)
from backtesting.specs import (
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    WalkForwardPolicy,
)
from backtesting.staging import StagingConfig
from backtesting.tests.fixtures import SERIES_HP, SERIES_NZ, T0, build_test_registry


class _LongLookbackForecaster(Forecaster):

    def __init__(self, lookback_seconds: int = 10 * 86400, *, include_children: bool = False) -> None:
        self._spec = ForecasterSpec(
            "long_lb", "1", HistorySpec(lookback_seconds, covariates=("temp_c",), include_children=include_children)
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            latest.load_kw, self.spec.name, self.spec.version,
        )


def _make_loader(
    start_utc: int, n_steps: int, *, include_entity_child: bool = False, with_covariates: bool = False
) -> InMemoryContextLoader:
    pts_hp = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 100.0 + (i % 24) * 2.5, 10) for i in range(n_steps))
    pts_nz = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 500.0 + (i % 12) * 5.0, 2) for i in range(n_steps))
    covs_hp = (
        (("temp_c", tuple(CovariatePoint(start_utc + i * INTERVAL_SECONDS, 15.0 + (i % 6)) for i in range(n_steps))),)
        if with_covariates else ()
    )
    covs_nz = (
        (("temp_c", tuple(CovariatePoint(start_utc + i * INTERVAL_SECONDS, 12.0 + (i % 6)) for i in range(n_steps))),)
        if with_covariates else ()
    )
    children = (
        (InMemorySeriesData(SeriesRef("heatpump", "entity", "secret-home-99"), "America/Los_Angeles", points=pts_hp),)
        if include_entity_child else ()
    )
    return InMemoryContextLoader(
        (
            InMemorySeriesData(SERIES_HP, "America/Los_Angeles", points=pts_hp, covariates=covs_hp, children=children, cohort_size=10),
            InMemorySeriesData(SERIES_NZ, "Pacific/Auckland", points=pts_nz, covariates=covs_nz),
        ),
        default_keys={("nz_emi", "total"): "NZ"},
    )


def _strip_compute_times(result_dict: dict[str, object]) -> dict[str, object]:
    copy = json.loads(json.dumps(result_dict))
    copy["predictions_path"] = None
    for row in copy["results"]:
        row["overall"]["compute"] = {"fit_seconds": 0.0, "predict_seconds": 0.0, "peak_rss_mb": None}
        for fold in row["folds"]:
            fold["summary"]["compute"] = {"fit_seconds": 0.0, "predict_seconds": 0.0, "peak_rss_mb": None}
    return copy


class SliceBundleTest(unittest.TestCase):
    def test_roundtrip_reproduces_identical_verify_train_and_mc_results(self) -> None:
        reg = build_test_registry()
        eval_start = T0 + 2 * 86400
        eval_end = eval_start + 3 * 86400
        loader = _make_loader(T0, 8 * 288, include_entity_child=True)
        clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
        cases = [
            ExperimentSpec(
                "verify_eq", RunMode.VERIFY,
                (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
                (SERIES_HP, SeriesRef("nz_emi", "total")),
                HistorySubset(eval_start, eval_end),
                WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
            ),
            ExperimentSpec(
                "train_eq", RunMode.TRAIN_AND_VERIFY,
                (ModelCandidateSpec("quantile_margin", "quantile_margin", ModelKind.TRAINABLE),),
                (SERIES_HP, SERIES_NZ),
                HistorySubset(eval_start, eval_end),
                WalkForwardPolicy("expanding", 86400, refit_cadence_seconds=86400, origin_stride_seconds=3600),
            ),
            ExperimentSpec(
                "mc_eq", RunMode.MONTE_CARLO,
                (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
                (SERIES_HP,),
                HistorySubset(eval_start, eval_end),
                WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
                monte_carlo=MonteCarloSpec(T0, eval_start, 2 * 86400, generator="empirical_copula", trials=2, seed_base=7),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, spec in enumerate(cases):
                with self.subTest(mode=spec.mode.value):
                    bdir = root / f"bundle-{idx}"
                    manifest = export_slice_bundle(
                        loader, (spec,), bdir, forecaster_registry=reg, staging_config=StagingConfig(chunk_seconds=86400)
                    )
                    loaded_loader, loaded_manifest = load_slice_bundle(bdir)
                    self.assertEqual(loaded_manifest, manifest)
                    direct_out = root / f"direct-{idx}"
                    bundle_out = root / f"from-bundle-{idx}"
                    r1 = BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(spec, run_id=f"r-{idx}", out_dir=direct_out)
                    r2 = BacktestRunner(loaded_loader, forecaster_registry=reg, clock=clock).run(spec, run_id=f"r-{idx}", out_dir=bundle_out)
                    self.assertEqual(_strip_compute_times(r1.to_dict()), _strip_compute_times(r2.to_dict()))
                    self.assertEqual(
                        (direct_out / "predictions.csv").read_text(encoding="utf-8"),
                        (bundle_out / "predictions.csv").read_text(encoding="utf-8"),
                    )

    def test_dynamic_lookback_zero_lookahead_and_privacy_exclusions(self) -> None:
        reg = ForecasterRegistry()
        reg.register(_LongLookbackForecaster(lookback_seconds=3 * 86400).spec, lambda _p: _LongLookbackForecaster(3 * 86400))
        eval_start = T0 + 4 * 86400
        eval_end = eval_start + 86400
        loader = _make_loader(T0, 7 * 288, include_entity_child=True, with_covariates=True)
        spec = ExperimentSpec(
            "lb_check", RunMode.VERIFY,
            (ModelCandidateSpec("long_lb", "long_lb", ModelKind.DIRECT),),
            (SERIES_HP,),
            HistorySubset(eval_start, eval_end),
            WalkForwardPolicy("expanding", 43200, origin_stride_seconds=3600),
            include_persistence_baseline=False,
        )
        plan = compute_required_export_window((spec,), forecaster_registry=reg)
        self.assertEqual(plan.export_start_utc, eval_start - 3 * 86400)
        self.assertEqual(plan.export_end_utc, eval_end - INTERVAL_SECONDS)
        self.assertEqual(plan.covariates, ("temp_c",))
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            manifest = export_slice_bundle(loader, (spec,), bdir, forecaster_registry=reg)
            raw_manifest = (bdir / MANIFEST_FILENAME).read_text(encoding="utf-8")
            raw_series = gzip.decompress((bdir / SERIES_FILENAME).read_bytes()).decode("utf-8")
            self.assertNotIn("secret-home-99", raw_manifest)
            self.assertNotIn("secret-home-99", raw_series)
            self.assertNotIn("gs://", raw_manifest)
            self.assertNotIn("/var/lib", raw_manifest)
            loaded_loader, _ = load_slice_bundle(bdir)
            self.assertIsNone(loaded_loader.load_actual(SERIES_HP, eval_end))
            self.assertIsNotNone(loaded_loader.load_actual(SERIES_HP, eval_end - INTERVAL_SECONDS))
            self.assertEqual(manifest.export_end_utc, eval_end - INTERVAL_SECONDS)

    def test_privacy_guards_reject_entity_series_and_include_children(self) -> None:
        reg = build_test_registry()
        entity_spec = ExperimentSpec(
            "bad_entity", RunMode.VERIFY,
            (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            (SeriesRef("heatpump", "entity", "home-1"),),
            HistorySubset(T0, T0 + 2 * 86400),
            WalkForwardPolicy("expanding", 86400),
        )
        with self.assertRaisesRegex(ValueError, "entity"):
            compute_required_export_window((entity_spec,), forecaster_registry=reg)

        child_reg = ForecasterRegistry()
        child_fc = _LongLookbackForecaster(lookback_seconds=3600, include_children=True)
        child_reg.register(child_fc.spec, lambda _p: child_fc)
        child_spec = ExperimentSpec(
            "bad_children", RunMode.VERIFY,
            (ModelCandidateSpec("long_lb", "long_lb", ModelKind.DIRECT),),
            (SERIES_HP,),
            HistorySubset(T0, T0 + 2 * 86400),
            WalkForwardPolicy("expanding", 86400),
            include_persistence_baseline=False,
        )
        with self.assertRaisesRegex(ValueError, "include_children"):
            compute_required_export_window((child_spec,), forecaster_registry=child_reg)

    def test_tamper_detection_and_schema_version_rejection(self) -> None:
        reg = build_test_registry()
        loader = _make_loader(T0, 3 * 288)
        spec = ExperimentSpec(
            "tamper", RunMode.VERIFY,
            (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            (SERIES_HP,),
            HistorySubset(T0 + 86400, T0 + 2 * 86400),
            WalkForwardPolicy("expanding", 43200),
        )
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            export_slice_bundle(loader, (spec,), bdir, forecaster_registry=reg)
            (bdir / SERIES_FILENAME).write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_slice_bundle(bdir)

            bdir2 = Path(tmp) / "bundle2"
            export_slice_bundle(loader, (spec,), bdir2, forecaster_registry=reg)
            mdata = json.loads((bdir2 / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            mdata["schema_version"] = SLICE_SCHEMA_VERSION + 1
            (bdir2 / MANIFEST_FILENAME).write_text(json.dumps(mdata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_slice_bundle(bdir2)

        with self.assertRaises(ValueError):
            SliceBundleManifest(99, "a" * 64, ("heatpump/fleet_total",), T0, T0 + 300)

    def test_artifact_bundling_from_local_and_in_memory_stores(self) -> None:
        reg = build_test_registry()
        loader = _make_loader(T0, 4 * 288)
        prov = ArtifactProvenance("pers-art-1", (SERIES_HP,), T0 + 86400, 3600, 0.999, T0 + 86400)
        spec = ExperimentSpec(
            "art_spec", RunMode.VERIFY,
            (ModelCandidateSpec("pers_art", "persistence", ModelKind.ARTIFACT, artifact_id="pers-art-1"),),
            (SERIES_HP,),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_store = LocalForecasterStore(root / "src-art", reg)
            local_store.save(PersistenceForecaster(), prov)
            bdir1 = root / "bundle-local"
            m1 = export_slice_bundle(loader, (spec,), bdir1, forecaster_registry=reg, forecaster_store=local_store)
            self.assertEqual(m1.artifact_ids, ("pers-art-1",))
            bundled_store1 = LocalForecasterStore(bundle_artifacts_dir(bdir1), reg)
            self.assertEqual(bundled_store1.load("pers-art-1").manifest.artifact_id, "pers-art-1")

            mem_store = InMemoryForecasterStore(reg)
            mem_store.save(PersistenceForecaster(), prov)
            bdir2 = root / "bundle-mem"
            m2 = export_slice_bundle(loader, (spec,), bdir2, forecaster_registry=reg, forecaster_store=mem_store)
            self.assertEqual(m2.artifact_ids, ("pers-art-1",))
            bundled_store2 = LocalForecasterStore(bundle_artifacts_dir(bdir2), reg)
            self.assertEqual(bundled_store2.load("pers-art-1").manifest.artifact_id, "pers-art-1")

    def test_slice_bundle_preserves_normalize_by_active_entities(self) -> None:
        reg = build_test_registry()
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 100.0 + i, 5) for i in range(48))
        loader = InMemoryContextLoader([
            InMemorySeriesData(SERIES_HP, "UTC", pts, normalize_by_active_entities=True),
            InMemorySeriesData(SERIES_NZ, "Pacific/Auckland", pts, normalize_by_active_entities=False),
        ])
        spec = ExperimentSpec(
            "norm_rt", RunMode.VERIFY,
            (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            (SERIES_HP, SERIES_NZ),
            HistorySubset(T0 + 24 * INTERVAL_SECONDS, T0 + 48 * INTERVAL_SECONDS),
            WalkForwardPolicy("expanding", 12 * INTERVAL_SECONDS, origin_stride_seconds=3600),
        )
        with tempfile.TemporaryDirectory() as tmp:
            export_slice_bundle(loader, (spec,), tmp, forecaster_registry=reg)
            reloaded, _ = load_slice_bundle(tmp)
            self.assertIs(reloaded.load_context(SERIES_HP, T0 + 36 * INTERVAL_SECONDS, HistorySpec(3600)).normalize_by_active_entities, True)
            self.assertIs(reloaded.load_context(SERIES_NZ, T0 + 36 * INTERVAL_SECONDS, HistorySpec(3600)).normalize_by_active_entities, False)


if __name__ == "__main__":
    unittest.main()
