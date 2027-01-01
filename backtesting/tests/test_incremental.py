from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from forecast_data import INTERVAL_SECONDS
from forecasting import (
    CandidateRecord,
    CandidateRegistry,
    CandidateSeriesScore,
    ForecasterRegistry,
    ForecasterSpec,
    HistorySpec,
    PersistenceForecaster,
    default_registry,
)

from backtesting.incremental import (
    IncrementalPlan,
    SelectedModelReason,
    collect_changed_files,
    format_incremental_skip_markdown,
    plan_incremental_run,
    resolve_model_source_path,
    resolve_pinned_window,
)
from backtesting.specs import ModelCandidateSpec, ModelKind, RunMode
from backtesting.tests.fixtures import SERIES_HP, SERIES_NZ, T0, build_test_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_SERIES = (SERIES_HP.canonical_id, SERIES_NZ.canonical_id)
W1_START, W1_END = T0, T0 + 10 * 86400
W2_START, W2_END = T0 + 7 * 86400, T0 + 17 * 86400


def _make_record(
    model_name: str,
    model_version: str = "1",
    *,
    artifact_id: str | None = None,
    series_ids: tuple[str, ...] = CANONICAL_SERIES,
    horizon_seconds: int = 3600,
    target_quantile: float = 0.999,
    subset_start_utc: int = W1_START,
    subset_end_utc: int = W1_END,
    evaluated_at_utc: int = W1_END + 60,
    params: tuple[tuple[str, int], ...] = (),
) -> CandidateRecord:
    scores = tuple(CandidateSeriesScore(sid, 288, 288, 0.5, 0.0) for sid in series_ids)
    return CandidateRecord(
        forecaster_id=f"{model_name}@{model_version}",
        model_name=model_name,
        model_version=model_version,
        params=params,
        artifact_id=artifact_id,
        artifact_gcs_uri=f"gs://test-bucket/backtest-artifacts/{artifact_id}" if artifact_id else None,
        horizon_seconds=horizon_seconds,
        target_quantile=target_quantile,
        run_id="run-1",
        run_mode="train_and_verify" if artifact_id else "verify",
        spec_sha256="a" * 64,
        subset_start_utc=subset_start_utc,
        subset_end_utc=subset_end_utc,
        evaluated_at_utc=evaluated_at_utc,
        series_scores=scores,
    )


class _VersionedPersistence(PersistenceForecaster):
    @property
    def spec(self) -> ForecasterSpec:
        return ForecasterSpec("persistence", "2", HistorySpec(INTERVAL_SECONDS))


class GitChangedFilesTest(unittest.TestCase):
    def test_collect_changed_files_from_real_git_repo_and_injected_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for cmd in (
                ["git", "init", "-q"],
                ["git", "config", "user.email", "test@example.com"],
                ["git", "config", "user.name", "Test User"],
            ):
                subprocess.run(cmd, cwd=repo, check=True)
            (repo / "forecasting").mkdir()
            (repo / "forecasting" / "a.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            (repo / "forecasting" / "a.py").write_text("x = 2\n", encoding="utf-8")
            (repo / "forecasting" / "b.py").write_text("y = 3\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "edit"], cwd=repo, check=True)

            changed = collect_changed_files(repo, "HEAD~1..HEAD")
            self.assertEqual(changed, frozenset({"forecasting/a.py", "forecasting/b.py"}))

        def fake_ok(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(["git"], 0, stdout="./forecasting\\m.py\n\nREADME.md\n", stderr="")

        self.assertEqual(
            collect_changed_files(REPO_ROOT, "HEAD~1..HEAD", run_cmd=fake_ok),
            frozenset({"forecasting/m.py", "README.md"}),
        )

        def fake_fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(["git"], 128, stdout="", stderr="unknown revision")

        with self.assertRaises(RuntimeError):
            collect_changed_files(REPO_ROOT, "HEAD~1..HEAD", run_cmd=fake_fail)

        for bad_range in ("", "  ", "--stat", "HEAD~1 HEAD", "HEAD\x00"):
            with self.assertRaises(ValueError):
                collect_changed_files(REPO_ROOT, bad_range, run_cmd=fake_ok)
        with self.assertRaises(TypeError):
            collect_changed_files("/tmp/repo", "HEAD~1..HEAD", run_cmd=fake_ok)  # type: ignore[arg-type]


class SourceResolutionAndWindowPinningTest(unittest.TestCase):
    def test_resolve_model_source_path_for_direct_trainable_and_external_root(self) -> None:
        default_reg = default_registry()
        for name in default_reg.names:
            with self.subTest(model=name):
                src_path = resolve_model_source_path(default_reg, name, ModelKind.DIRECT, REPO_ROOT)
                assert src_path is not None
                self.assertTrue(src_path.startswith("forecasting/"), src_path)
                self.assertTrue(src_path.endswith(".py"), src_path)
                self.assertTrue((REPO_ROOT / src_path).is_file(), src_path)

        reg = build_test_registry()
        self.assertEqual(
            resolve_model_source_path(reg, "persistence", ModelKind.DIRECT, REPO_ROOT),
            "forecasting/baselines/persistence.py",
        )
        self.assertEqual(
            resolve_model_source_path(reg, "quantile_margin", ModelKind.TRAINABLE, REPO_ROOT),
            "backtesting/tests/fixtures.py",
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(resolve_model_source_path(reg, "persistence", ModelKind.DIRECT, Path(tmp)))

    def test_resolve_pinned_window_prefers_freshest_canonical_end_and_validates(self) -> None:
        self.assertIsNone(resolve_pinned_window(None, series_ids=CANONICAL_SERIES))
        self.assertIsNone(resolve_pinned_window(CandidateRegistry(), series_ids=CANONICAL_SERIES))

        non_canon = CandidateRegistry(
            updated_at_utc=W2_END,
            candidates=(
                _make_record("persistence", horizon_seconds=7200, subset_start_utc=W2_START, subset_end_utc=W2_END),
                _make_record("seasonal_quantile", series_ids=(SERIES_HP.canonical_id,), subset_start_utc=W2_START, subset_end_utc=W2_END),
            ),
        )
        self.assertIsNone(resolve_pinned_window(non_canon, series_ids=CANONICAL_SERIES))

        mixed = CandidateRegistry(
            updated_at_utc=W2_END + 500,
            candidates=(
                _make_record("persistence", subset_start_utc=W1_START, subset_end_utc=W1_END, evaluated_at_utc=W2_END + 400),
                _make_record("seasonal_quantile", subset_start_utc=W2_START, subset_end_utc=W2_END, evaluated_at_utc=W2_END + 60),
            ),
        )
        self.assertEqual(resolve_pinned_window(mixed, series_ids=CANONICAL_SERIES), (W2_START, W2_END))

        with self.assertRaises(TypeError):
            resolve_pinned_window("bad", series_ids=CANONICAL_SERIES)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=())
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=(SERIES_HP.canonical_id, SERIES_HP.canonical_id))
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=CANONICAL_SERIES, target_quantile=1.0)


class PlanIncrementalRunTest(unittest.TestCase):
    def test_empty_registry_selects_all_direct_and_skips_when_up_to_date(self) -> None:
        reg = default_registry()
        direct_names = reg.names
        plan0 = plan_incremental_run(RunMode.VERIFY, reg, None, series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT)
        self.assertFalse(plan0.is_empty)
        self.assertIsNone(plan0.pinned_window)
        self.assertEqual([s.spec.name for s in plan0.selected], list(direct_names))
        self.assertTrue(all(s.reasons == ("missing_from_candidates",) for s in plan0.selected))

        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in direct_names),
        )
        plan_noop = plan_incremental_run(
            RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/README.md", "forecasting/tests/test_seasonal_quantile.py"),
            repo_root=REPO_ROOT,
        )
        self.assertTrue(plan_noop.is_empty)
        self.assertEqual(plan_noop.skipped_models, direct_names)
        self.assertEqual(plan_noop.pinned_window, (W1_START, W1_END))

        md = format_incremental_skip_markdown(plan_noop)
        self.assertIn("Incremental Backtest Skipped (`verify`)", md)
        self.assertIn("`persistence`", md)
        self.assertIn("`forecasting/README.md`", md)

    def test_source_modification_version_bump_and_window_mismatch_selection(self) -> None:
        reg = default_registry()
        direct_names = reg.names
        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in direct_names),
        )
        plan_mod = plan_incremental_run(
            RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/baselines/chronos2.py",),
            repo_root=REPO_ROOT,
        )
        self.assertEqual([s.spec.name for s in plan_mod.selected], ["chronos2_small"])
        self.assertEqual(plan_mod.selected[0].reasons, ("source_modified",))
        self.assertEqual(plan_mod.selected[0].source_path, "forecasting/baselines/chronos2.py")
        self.assertEqual(plan_mod.skipped_models, tuple(n for n in direct_names if n != "chronos2_small"))
        self.assertEqual(plan_mod.pinned_window, (W1_START, W1_END))
        self.assertEqual(plan_mod.to_dict()["selected"][0]["name"], "chronos2_small")

        bumped_reg = ForecasterRegistry()
        bumped_reg.register(_VersionedPersistence().spec, lambda _p: _VersionedPersistence())
        plan_bump = plan_incremental_run(RunMode.VERIFY, bumped_reg, covered, series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT)
        self.assertEqual([s.spec.name for s in plan_bump.selected], ["persistence"])
        self.assertEqual(plan_bump.selected[0].reasons, ("missing_from_candidates",))

        skewed = CandidateRegistry(
            updated_at_utc=W2_END,
            candidates=(
                _make_record("persistence", subset_start_utc=W1_START, subset_end_utc=W1_END),
                *(
                    _make_record(name, subset_start_utc=W2_START, subset_end_utc=W2_END)
                    for name in direct_names
                    if name != "persistence"
                ),
            ),
        )
        plan_win = plan_incremental_run(RunMode.VERIFY, reg, skewed, series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT)
        self.assertEqual([s.spec.name for s in plan_win.selected], ["persistence"])
        self.assertEqual(plan_win.selected[0].reasons, ("window_mismatch",))
        self.assertEqual(plan_win.pinned_window, (W2_START, W2_END))

    def test_heavy_helper_edits_stay_isolated_to_owning_model(self) -> None:
        reg = default_registry()
        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in reg.names),
        )
        cases = (
            ("forecasting/baselines/_chronos2_runtime.py", "chronos2_small"),
            ("forecasting/baselines/_chronos3_runtime.py", "chronos3_tiny"),
            ("forecasting/baselines/_timestral_backend.py", "timestral_28m"),
            ("forecasting/baselines/_toto_math.py", "toto_2_22m"),
        )
        for changed_path, expected_model in cases:
            with self.subTest(changed_path=changed_path):
                plan = plan_incremental_run(
                    RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
                    changed_files=(changed_path, "forecasting/tests/test_chronos2.py", "README.md"),
                    repo_root=REPO_ROOT,
                )
                self.assertEqual([s.spec.name for s in plan.selected], [expected_model])
                self.assertEqual(plan.selected[0].reasons, ("source_modified",))

        shared_chronos = plan_incremental_run(
            RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/baselines/_chronos_shared.py",),
            repo_root=REPO_ROOT,
        )
        self.assertEqual({s.spec.name for s in shared_chronos.selected}, {"chronos2_small", "chronos3_tiny"})
        self.assertTrue(all(s.reasons == ("source_modified",) for s in shared_chronos.selected))
        self.assertIn("timestral_28m", shared_chronos.skipped_models)
        self.assertIn("toto_2_22m", shared_chronos.skipped_models)

        covered_trainable = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(
                _make_record(spec.name, spec.version, artifact_id=f"{spec.name}-art")
                for spec in reg.trainable_specs
            ),
        )
        trainable_cases = (
            ("forecasting/baselines/_chronos2_runtime.py", {"calibrated_chronos"}),
            ("forecasting/baselines/_chronos3_runtime.py", {"calibrated_chronos3"}),
            ("forecasting/baselines/_chronos_shared.py", {"calibrated_chronos", "calibrated_chronos3"}),
        )
        for changed_path, expected_names in trainable_cases:
            with self.subTest(trainable_changed_path=changed_path):
                tplan = plan_incremental_run(
                    RunMode.TRAIN_AND_VERIFY, reg, covered_trainable, series_ids=CANONICAL_SERIES,
                    changed_files=(changed_path,),
                    repo_root=REPO_ROOT,
                )
                self.assertEqual({s.spec.name for s in tplan.selected}, expected_names)
                self.assertTrue(all(s.reasons == ("source_modified",) for s in tplan.selected))

        covered_1w = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(
                _make_record(spec.name, spec.version, horizon_seconds=604_800, artifact_id=f"{spec.name}-art")
                for spec in reg.trainable_specs
            ),
        )
        tplan_crest = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, reg, covered_1w, series_ids=CANONICAL_SERIES,
            horizon_seconds=604_800,
            changed_files=("forecasting/trainable/_temporal_hier_chronos_crest.py",),
            repo_root=REPO_ROOT,
        )
        self.assertEqual({s.spec.name for s in tplan_crest.selected}, {"temporal_hier_chronos"})
        tplan_c3_1w = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, reg, covered_1w, series_ids=CANONICAL_SERIES,
            horizon_seconds=604_800,
            changed_files=("forecasting/baselines/_chronos3_runtime.py",),
            repo_root=REPO_ROOT,
        )
        self.assertEqual({s.spec.name for s in tplan_c3_1w.selected}, {"calibrated_chronos3", "temporal_hier_chronos"})

    def test_fast_baseline_and_helper_edits_cascade_to_fast_tier_only(self) -> None:
        from forecasting import ComputeTier

        reg = default_registry()
        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in reg.names),
        )
        fast_names = {s.name for s in reg.specs if s.compute_tier is ComputeTier.FAST}
        heavy_names = {s.name for s in reg.specs if s.compute_tier is ComputeTier.HEAVY}
        cases = (
            ("forecasting/baselines/seasonal_quantile.py", "seasonal_quantile"),
            ("forecasting/baselines/_hedge_eval.py", "pinball_hedge_ensemble"),
            ("forecasting/baselines/_evt_residuals.py", "evt_pot_residual"),
        )
        for changed_path, direct_name in cases:
            with self.subTest(changed_path=changed_path):
                plan = plan_incremental_run(
                    RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
                    changed_files=(changed_path,), repo_root=REPO_ROOT,
                )
                by_name = {s.spec.name: s.reasons for s in plan.selected}
                self.assertEqual(set(by_name), fast_names)
                self.assertEqual(set(plan.skipped_models), heavy_names)
                self.assertEqual(by_name[direct_name], ("source_modified",))
                for peer in fast_names - {direct_name}:
                    self.assertEqual(by_name[peer], ("shared_source_modified",))

    def test_shared_runtime_edits_fail_closed_to_all_models(self) -> None:
        reg = default_registry()
        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in reg.names),
        )
        shared_paths = (
            "forecasting/data_adapter.py",
            "forecasting/models.py",
            "forecasting/baselines/_tail_math.py",
            "forecast_data/sources/nz_emi.py",
            "backtesting/engine.py",
            "forecasting/baselines/_unknown_helper.py",
        )
        for changed_path in shared_paths:
            with self.subTest(changed_path=changed_path):
                plan = plan_incremental_run(
                    RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
                    changed_files=(changed_path,), repo_root=REPO_ROOT,
                )
                self.assertEqual({s.spec.name for s in plan.selected}, set(reg.names))
                self.assertEqual(plan.skipped_models, ())
                self.assertTrue(all(s.reasons == ("shared_source_modified",) for s in plan.selected))

        plan_mixed = plan_incremental_run(
            RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/data_adapter.py", "forecasting/baselines/knn_trajectory_analog.py"),
            repo_root=REPO_ROOT,
        )
        by_name = {s.spec.name: s.reasons for s in plan_mixed.selected}
        self.assertEqual(set(by_name), set(reg.names))
        self.assertEqual(by_name["knn_trajectory_analog"], ("source_modified", "shared_source_modified"))
        self.assertEqual(by_name["pinball_hedge_ensemble"], ("shared_source_modified",))
        self.assertEqual(by_name["chronos2_small"], ("shared_source_modified",))

    def test_ignored_ops_files_and_cross_kind_edits_skip_cleanly(self) -> None:
        reg = default_registry()
        covered = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=tuple(_make_record(name) for name in reg.names),
        )
        plan_ignored = plan_incremental_run(
            RunMode.VERIFY, reg, covered, series_ids=CANONICAL_SERIES,
            changed_files=(
                "forecasting/cli.py",
                "forecasting/snapshot.py",
                "forecasting/__init__.py",
                "forecasting/tests/test_models.py",
                "backtesting/tests/test_incremental.py",
                "site/src/app.ts",
                "infra/workflows/backtest.sh",
            ),
            repo_root=REPO_ROOT,
        )
        self.assertTrue(plan_ignored.is_empty)

        treg = build_test_registry()
        with_art = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=(_make_record("persistence"), _make_record("quantile_margin", artifact_id="qm-art-1")),
        )
        plan_cross = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, treg, with_art, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/baselines/persistence.py",), repo_root=REPO_ROOT,
        )
        self.assertTrue(plan_cross.is_empty)
        plan_shared_train = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, treg, with_art, series_ids=CANONICAL_SERIES,
            changed_files=("forecasting/data_adapter.py",), repo_root=REPO_ROOT,
        )
        self.assertEqual([s.spec.name for s in plan_shared_train.selected], ["quantile_margin"])
        self.assertEqual(plan_shared_train.selected[0].reasons, ("shared_source_modified",))

    def test_trainable_mode_pins_to_canonical_window_and_validates_errors(self) -> None:
        empty_train = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, default_registry(model_names=("persistence",)), None,
            series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT,
        )
        self.assertTrue(empty_train.is_empty)
        self.assertIn("(none registered)", format_incremental_skip_markdown(empty_train))

        reg = build_test_registry()
        direct_only = CandidateRegistry(updated_at_utc=W1_END, candidates=(_make_record("persistence"),))
        plan_new_train = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, reg, direct_only, series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT,
        )
        self.assertEqual([s.spec.name for s in plan_new_train.selected], ["quantile_margin"])
        self.assertEqual(plan_new_train.selected[0].spec.kind, ModelKind.TRAINABLE)
        self.assertEqual(plan_new_train.pinned_window, (W1_START, W1_END))

        with_art = CandidateRegistry(
            updated_at_utc=W1_END,
            candidates=(_make_record("persistence"), _make_record("quantile_margin", artifact_id="qm-art-1")),
        )
        plan_skip_train = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, reg, with_art, series_ids=CANONICAL_SERIES, repo_root=REPO_ROOT,
        )
        self.assertTrue(plan_skip_train.is_empty)
        plan_mod_train = plan_incremental_run(
            RunMode.TRAIN_AND_VERIFY, reg, with_art, series_ids=CANONICAL_SERIES,
            changed_files=("backtesting/tests/fixtures.py",), repo_root=REPO_ROOT,
        )
        self.assertEqual([s.spec.name for s in plan_mod_train.selected], ["quantile_margin"])
        self.assertEqual(plan_mod_train.selected[0].reasons, ("source_modified",))

        with self.assertRaises(ValueError):
            plan_incremental_run(RunMode.MONTE_CARLO, reg, None, series_ids=CANONICAL_SERIES)
        with self.assertRaises(TypeError):
            plan_incremental_run("verify", reg, None, series_ids=CANONICAL_SERIES)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_incremental_run(RunMode.VERIFY, "bad", None, series_ids=CANONICAL_SERIES)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SelectedModelReason(ModelCandidateSpec("p", "persistence", ModelKind.DIRECT), "1", ("unknown",))
        with self.assertRaises(ValueError):
            IncrementalPlan(RunMode.VERIFY, (), (), W1_START, None)
        with self.assertRaises(ValueError):
            IncrementalPlan(RunMode.VERIFY, (), (), W1_END, W1_START)
        with self.assertRaises(TypeError):
            format_incremental_skip_markdown("bad")  # type: ignore[arg-type]

        many_files = tuple(f"forecasting/f{i}.py" for i in range(12))
        md_many = format_incremental_skip_markdown(IncrementalPlan(RunMode.VERIFY, (), ("persistence",), None, None, many_files))
        self.assertIn("(+2 more)", md_many)


    def test_incremental_plan_filters_horizon_incompatible_models(self) -> None:
        from forecasting import HORIZON_1M_SECONDS

        reg = default_registry()
        plan_1m = plan_incremental_run(
            RunMode.VERIFY, reg, None, series_ids=CANONICAL_SERIES, horizon_seconds=HORIZON_1M_SECONDS, repo_root=REPO_ROOT,
        )
        selected_names = {item.spec.name for item in plan_1m.selected}
        incompat_names = {name for name, _ in plan_1m.incompatible_models}
        self.assertIn("persistence", selected_names)
        self.assertNotIn("chronos2_small", selected_names)
        self.assertIn("chronos2_small", incompat_names)
        self.assertIn("diurnal_ratio", incompat_names)
        self.assertEqual(IncrementalPlan.from_dict(plan_1m.to_dict()), plan_1m)
        skip_md = format_incremental_skip_markdown(
            IncrementalPlan(RunMode.VERIFY, (), ("persistence",), None, None, (), (("chronos2_small", "cap"),))
        )
        self.assertIn("Skipped (incompatible with horizon): `chronos2_small` (cap).", skip_md)


if __name__ == "__main__":
    unittest.main()
