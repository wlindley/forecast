from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting import (
    ComputeTier,
    Forecast,
    ForecastContext,
    Forecaster,
    ForecasterRegistry,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemorySeriesData,
    LocalForecasterStore,
)

from backtesting.candidates import extract_canonical_candidates
from backtesting.incremental import IncrementalPlan, SelectedModelReason
from backtesting.runner import BacktestRunner, compute_spec_sha256
from backtesting.sharding import (
    FAST_SHARD_BASE_ID,
    SHARD_PLAN_SCHEMA_VERSION,
    PassPlan,
    ShardedRunPlan,
    merge_pass_results,
    plan_shards,
)
from backtesting.slice_bundle import export_slice_bundle, load_slice_bundle
from backtesting.snapshot import build_models_snapshot
from backtesting.specs import (
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    RunMode,
    WalkForwardPolicy,
)
from backtesting.tests.fixtures import (
    SERIES_HP,
    SERIES_NZ,
    T0,
    build_test_registry,
)


class _TaggedForecaster(Forecaster):

    def __init__(self, name: str, margin_kw: float, tier: ComputeTier) -> None:
        self._margin_kw = margin_kw
        self._spec = ForecasterSpec(name, "1", HistorySpec(3600), compute_tier=tier)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            latest.load_kw + self._margin_kw, self.spec.name, self.spec.version,
        )


def _build_tiered_registry() -> ForecasterRegistry:
    reg = build_test_registry()
    reg.register(_TaggedForecaster("fast_two", 1.0, ComputeTier.FAST).spec, lambda _p: _TaggedForecaster("fast_two", 1.0, ComputeTier.FAST))
    reg.register(_TaggedForecaster("heavy_a", 2.0, ComputeTier.HEAVY).spec, lambda _p: _TaggedForecaster("heavy_a", 2.0, ComputeTier.HEAVY))
    reg.register(_TaggedForecaster("heavy_b", 3.0, ComputeTier.HEAVY).spec, lambda _p: _TaggedForecaster("heavy_b", 3.0, ComputeTier.HEAVY))
    return reg


def _make_loader(start_utc: int, n_steps: int) -> InMemoryContextLoader:
    pts_hp = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 80.0 + (i % 12) * 2.0, 5) for i in range(n_steps))
    pts_nz = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 400.0 + (i % 8) * 3.0, 2) for i in range(n_steps))
    return InMemoryContextLoader((
        InMemorySeriesData(SERIES_HP, "America/Los_Angeles", points=pts_hp),
        InMemorySeriesData(SERIES_NZ, "Pacific/Auckland", points=pts_nz),
    ))


def _normalize_result(data: dict[str, object]) -> dict[str, object]:
    copy = json.loads(json.dumps(data))
    copy["predictions_path"] = None
    for row in copy["results"]:
        row["overall"]["compute"] = {"fit_seconds": 0.0, "predict_seconds": 0.0, "peak_rss_mb": None}
        for fold in row["folds"]:
            fold["summary"]["compute"] = {"fit_seconds": 0.0, "predict_seconds": 0.0, "peak_rss_mb": None}
    return copy


def _normalize_snapshot(snap: dict[str, object]) -> dict[str, object]:
    copy = json.loads(json.dumps(snap))
    for row in copy["payload"]["leaderboard"]:
        row["fitSeconds"] = 0.0
        row["predictSeconds"] = 0.0
        row["peakRssMb"] = None
    return copy


class ShardingPlanTest(unittest.TestCase):
    def test_plan_shards_groups_fast_and_isolates_heavy_models(self) -> None:
        reg = _build_tiered_registry()
        subset = HistorySubset(T0 + 86400, T0 + 3 * 86400)
        wf = WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600)
        mixed = ExperimentSpec(
            "mixed", RunMode.VERIFY,
            (
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT),
                ModelCandidateSpec("fast_two", "fast_two", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_b", "heavy_b", ModelKind.DIRECT),
            ),
            (SERIES_HP, SERIES_NZ), subset, wf,
        )
        shards = plan_shards(mixed, reg)
        self.assertEqual([s.shard_id for s in shards], [FAST_SHARD_BASE_ID, "heavy_a", "heavy_b"])
        self.assertEqual([m.alias for m in shards[0].spec.models], ["persistence", "fast_two"])
        self.assertEqual([s.compute_tier for s in shards], [ComputeTier.FAST, ComputeTier.HEAVY, ComputeTier.HEAVY])

        fast_only = replace(mixed, models=(ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),))
        self.assertEqual([s.shard_id for s in plan_shards(fast_only, reg)], [FAST_SHARD_BASE_ID])

        heavy_only = replace(mixed, models=(ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT),))
        self.assertEqual([s.shard_id for s in plan_shards(heavy_only, reg)], ["heavy_a"])

        verify_shards = plan_shards(mixed, reg, pass_name="verify")
        self.assertEqual([s.shard_id for s in verify_shards], ["verify-fast-baselines", "verify-heavy_a", "verify-heavy_b"])

    def test_sharded_run_plan_roundtrip_matrix_and_validation(self) -> None:
        reg = _build_tiered_registry()
        subset = HistorySubset(T0 + 86400, T0 + 3 * 86400)
        wf = WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600)
        spec_v = ExperimentSpec(
            "p_v", RunMode.VERIFY,
            (ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT), ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT)),
            (SERIES_HP,), subset, wf,
        )
        spec_t = ExperimentSpec(
            "p_t", RunMode.TRAIN_AND_VERIFY,
            (ModelCandidateSpec("quantile_margin", "quantile_margin", ModelKind.TRAINABLE),),
            (SERIES_HP,), subset, wf,
        )
        inc = IncrementalPlan(
            RunMode.VERIFY,
            (SelectedModelReason(ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT), "1", ("source_modified",)),),
            ("persistence",), T0 + 86400, T0 + 3 * 86400, ("forecasting/baselines/toto.py",),
        )
        p1 = PassPlan("verify", "gha-1-verify", spec_v, True, inc, plan_shards(spec_v, reg, pass_name="verify"))
        p2 = PassPlan("train_and_verify", "gha-1-train", spec_t, True, None, plan_shards(spec_t, reg, pass_name="train_and_verify"))
        run_plan = ShardedRunPlan(SHARD_PLAN_SCHEMA_VERSION, "gha-1", "push", (p1, p2))
        self.assertTrue(run_plan.has_shards)
        self.assertEqual(ShardedRunPlan.from_dict(run_plan.to_dict()), run_plan)
        matrix = run_plan.to_matrix_dict()
        self.assertEqual([e["shard_id"] for e in matrix["include"]], ["verify-fast-baselines", "verify-heavy_a", "train_and_verify-fast-baselines"])
        self.assertEqual(run_plan.get_shard("verify-heavy_a").compute_tier, ComputeTier.HEAVY)
        with self.assertRaises(KeyError):
            run_plan.get_shard("missing")
        with self.assertRaises(ValueError):
            ShardedRunPlan(99, "gha-1", "push", (p1,))


class ShardMergeTest(unittest.TestCase):
    def test_sharded_merge_matches_monolithic_result_snapshot_and_candidates(self) -> None:
        reg = _build_tiered_registry()
        loader = _make_loader(T0, 5 * 288)
        clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
        spec = ExperimentSpec(
            "equiv", RunMode.VERIFY,
            (
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT),
                ModelCandidateSpec("fast_two", "fast_two", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_b", "heavy_b", ModelKind.DIRECT),
            ),
            (SERIES_HP, SERIES_NZ),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        shards = plan_shards(spec, reg)
        pass_plan = PassPlan("main", "gha-42", spec, False, None, shards)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mono_dir = root / "mono"
            mono_res = BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(spec, run_id="gha-42", out_dir=mono_dir)
            bdir = root / "bundle"
            export_slice_bundle(loader, (spec,), bdir, forecaster_registry=reg)
            bundle_loader, _ = load_slice_bundle(bdir)
            shard_dirs: dict[str, Path] = {}
            for shard in shards:
                sdir = root / "shards" / shard.shard_id
                BacktestRunner(bundle_loader, forecaster_registry=reg, clock=clock).run(
                    shard.spec, run_id=f"gha-42-{shard.shard_id}", out_dir=sdir,
                )
                shard_dirs[shard.shard_id] = sdir
            merged_dir = root / "merged"
            merge_out = merge_pass_results(pass_plan, shard_dirs, merged_dir)
            self.assertFalse(merge_out.is_partial)
            self.assertEqual(merge_out.run_result.spec_sha256, compute_spec_sha256(spec))
            self.assertEqual(_normalize_result(merge_out.run_result.to_dict()), _normalize_result(mono_res.to_dict()))

            mono_snap = build_models_snapshot(mono_res, clock)
            merged_snap = build_models_snapshot(merge_out.run_result, clock)
            self.assertEqual(_normalize_snapshot(merged_snap), _normalize_snapshot(mono_snap))
            self.assertEqual(
                extract_canonical_candidates(merge_out.run_result),
                extract_canonical_candidates(mono_res),
            )

    def test_partial_merge_and_fail_closed_validation(self) -> None:
        reg = _build_tiered_registry()
        loader = _make_loader(T0, 4 * 288)
        clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
        spec = ExperimentSpec(
            "partial", RunMode.VERIFY,
            (
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_b", "heavy_b", ModelKind.DIRECT),
            ),
            (SERIES_HP,),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        shards = plan_shards(spec, reg)
        pass_plan = PassPlan("main", "gha-99", spec, False, None, shards)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dirs: dict[str, Path] = {}
            for shard in shards[:2]:
                sdir = root / shard.shard_id
                BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(
                    shard.spec, run_id=f"gha-99-{shard.shard_id}", out_dir=sdir,
                )
                shard_dirs[shard.shard_id] = sdir

            with self.assertRaisesRegex(ValueError, "Missing shard outputs"):
                merge_pass_results(pass_plan, shard_dirs, root / "strict-out", allow_partial=False)

            partial = merge_pass_results(pass_plan, shard_dirs, root / "partial-out", allow_partial=True)
            self.assertTrue(partial.is_partial)
            self.assertEqual(partial.completed_shards, (FAST_SHARD_BASE_ID, "heavy_a"))
            self.assertEqual(partial.failed_shards, ("heavy_b",))
            self.assertEqual(partial.missing_models, ("heavy_b",))
            self.assertEqual([r.model_alias for r in partial.run_result.results], ["persistence", "heavy_a"])

            with self.assertRaisesRegex(ValueError, "No shard outputs"):
                merge_pass_results(pass_plan, {}, root / "empty-out", allow_partial=True)

            with self.assertRaisesRegex(ValueError, "Unexpected shard"):
                merge_pass_results(pass_plan, {**shard_dirs, "rogue": root}, root / "extra-out", allow_partial=True)

            bad_csv = root / "bad-csv" / "heavy_a"
            bad_csv.mkdir(parents=True)
            (bad_csv / "run_result.json").write_text((shard_dirs["heavy_a"] / "run_result.json").read_text(encoding="utf-8"), encoding="utf-8")
            (bad_csv / "predictions.csv").write_text("wrong,header\n1,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid predictions.csv header"):
                merge_pass_results(pass_plan, {"heavy_a": bad_csv}, root / "bad-csv-out", allow_partial=True)

            bad_spec_dir = root / "bad-spec" / "heavy_a"
            bad_spec_dir.mkdir(parents=True)
            res_dict = json.loads((shard_dirs["heavy_a"] / "run_result.json").read_text(encoding="utf-8"))
            res_dict["spec"]["horizons_seconds"] = [1800]
            (bad_spec_dir / "run_result.json").write_text(json.dumps(res_dict), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match parent"):
                merge_pass_results(pass_plan, {"heavy_a": bad_spec_dir}, root / "bad-spec-out", allow_partial=True)

    def test_merge_collects_shard_trained_artifacts(self) -> None:
        reg = _build_tiered_registry()
        loader = _make_loader(T0, 4 * 288)
        clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
        spec = ExperimentSpec(
            "train_shards", RunMode.TRAIN_AND_VERIFY,
            (ModelCandidateSpec("quantile_margin", "quantile_margin", ModelKind.TRAINABLE),),
            (SERIES_HP,),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
            save_artifact_prefix="sharded",
        )
        shards = plan_shards(spec, reg)
        pass_plan = PassPlan("main", "gha-tr", spec, False, None, shards)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / shards[0].shard_id
            store = LocalForecasterStore(sdir / "artifacts", reg)
            BacktestRunner(loader, forecaster_registry=reg, forecaster_store=store, clock=clock).run(
                shards[0].spec, run_id="gha-tr-fast", out_dir=sdir,
            )
            merged_dir = root / "merged"
            out = merge_pass_results(pass_plan, {shards[0].shard_id: sdir}, merged_dir)
            self.assertEqual(len(out.trained_artifact_ids), 1)
            merged_store = LocalForecasterStore(merged_dir / "artifacts", reg)
            self.assertEqual(merged_store.load(out.trained_artifact_ids[0]).manifest.model_name, "quantile_margin")


    def test_partition_compatible_models_and_merge_preserves_skipped_models(self) -> None:
        from forecasting import HORIZON_1M_SECONDS, default_registry
        from backtesting.sharding import partition_compatible_models

        reg = default_registry()
        models = (
            ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
            ModelCandidateSpec("chronos2_small", "chronos2_small", ModelKind.DIRECT),
            ModelCandidateSpec("diurnal_ratio", "diurnal_ratio", ModelKind.DIRECT),
        )
        compat, skipped = partition_compatible_models(models, (HORIZON_1M_SECONDS,), reg)
        self.assertEqual([m.alias for m in compat], ["persistence"])
        self.assertEqual({s.model_alias for s in skipped}, {"chronos2_small", "diurnal_ratio"})
        spec = ExperimentSpec(
            "m1", RunMode.VERIFY, compat, (SERIES_HP,),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        shards = plan_shards(spec, reg, pass_name="h1m")
        pass_plan = PassPlan("h1m", "gha-1m", spec, False, None, shards, skipped)
        self.assertEqual(PassPlan.from_dict(pass_plan.to_dict()), pass_plan)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / shards[0].shard_id
            loader = _make_loader(T0, 4 * 288)
            clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
            BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(shards[0].spec, run_id="gha-1m-s", out_dir=sdir)
            merged = merge_pass_results(pass_plan, {shards[0].shard_id: sdir}, root / "merged")
            self.assertEqual({s.model_alias for s in merged.run_result.skipped_models}, {"chronos2_small", "diurnal_ratio"})

    def test_fast_model_chunking_heavy_series_batching_and_trainable_guard(self) -> None:
        reg = _build_tiered_registry()
        loader = _make_loader(T0, 4 * 288)
        clock = FakeClock(datetime(2026, 1, 10, tzinfo=timezone.utc))
        spec = ExperimentSpec(
            "scale_shards", RunMode.VERIFY,
            (
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("fast_two", "fast_two", ModelKind.DIRECT),
                ModelCandidateSpec("heavy_a", "heavy_a", ModelKind.DIRECT),
            ),
            (SERIES_HP, SERIES_NZ),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        shards = plan_shards(spec, reg, max_fast_models_per_shard=1, max_heavy_series_per_shard=1)
        self.assertEqual([s.shard_id for s in shards], ["fast-baselines-1", "fast-baselines-2", "heavy_a-s1", "heavy_a-s2"])
        train_spec = replace(
            spec, mode=RunMode.TRAIN_AND_VERIFY,
            models=(ModelCandidateSpec("quantile_margin", "quantile_margin", ModelKind.TRAINABLE),),
        )
        t_shards = plan_shards(train_spec, reg, max_heavy_series_per_shard=1)
        self.assertEqual([s.shard_id for s in t_shards], [FAST_SHARD_BASE_ID])
        self.assertEqual(t_shards[0].spec.series, (SERIES_HP, SERIES_NZ))

        pass_plan = PassPlan("main", "gha-scale", spec, False, None, shards)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mono = BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(spec, run_id="gha-scale", out_dir=root / "mono")
            sdirs: dict[str, Path] = {}
            for shard in shards:
                sdir = root / shard.shard_id
                BacktestRunner(loader, forecaster_registry=reg, clock=clock).run(shard.spec, run_id=f"gha-{shard.shard_id}", out_dir=sdir)
                sdirs[shard.shard_id] = sdir
            merged = merge_pass_results(pass_plan, sdirs, root / "merged")
            self.assertEqual(_normalize_result(merged.run_result.to_dict()), _normalize_result(mono.to_dict()))
            partial = merge_pass_results(pass_plan, {k: v for k, v in sdirs.items() if k != "heavy_a-s2"}, root / "partial", allow_partial=True)
            self.assertEqual(partial.missing_models, ("heavy_a",))

    def test_plan_shards_isolates_multiple_fast_trainable_models(self) -> None:
        reg = _build_tiered_registry()
        spec = ExperimentSpec(
            "multi_trainable", RunMode.TRAIN_AND_VERIFY,
            (
                ModelCandidateSpec("qm_a", "quantile_margin", ModelKind.TRAINABLE),
                ModelCandidateSpec("qm_b", "quantile_margin", ModelKind.TRAINABLE),
            ),
            (SERIES_HP, SERIES_NZ),
            HistorySubset(T0 + 86400, T0 + 3 * 86400),
            WalkForwardPolicy("expanding", 86400, origin_stride_seconds=3600),
        )
        shards = plan_shards(spec, reg)
        self.assertEqual([s.shard_id for s in shards], ["fast-baselines-1", "fast-baselines-2"])
        self.assertEqual([tuple(m.alias for m in s.spec.models) for s in shards], [("qm_a",), ("qm_b",)])


if __name__ == "__main__":
    unittest.main()
