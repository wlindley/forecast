"""Boundary, schema-contract, and streaming trace tests for `backtesting.snapshot`."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting import LocalForecasterStore, SeriesRef
from status_page.models import SectionCategory, SectionSnapshot, SectionStatus

from backtesting.engine import BacktestRunResult, SavedArtifactRecord, SeriesModelResult
from backtesting.metrics import BacktestEvaluationSummary, ComputeCost
from backtesting.runner import PREDICTION_CSV_COLUMNS, BacktestRunner, compute_spec_sha256
from backtesting.snapshot import (
    MAX_DETAIL_POINTS,
    MAX_EXCEEDANCE_MARKERS,
    MAX_RECENT_RUNS,
    MODELS_CATEGORY,
    MODELS_FRESHNESS_SECONDS,
    MODELS_SCHEMA_VERSION,
    MODELS_SECTION_ID,
    MODELS_TITLE,
    build_models_snapshot,
    write_models_snapshot,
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
from backtesting.tests.fixtures import SERIES, T0, build_test_registry, make_diurnal_loader

_NOW = datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc)
_SERIES_B = SeriesRef("heatpump", "fleet_total")


def _base_subset(steps: int = 96) -> HistorySubset:
    return HistorySubset(T0, T0 + steps * INTERVAL_SECONDS)


def _base_wf() -> WalkForwardPolicy:
    return WalkForwardPolicy(
        window_type="expanding",
        initial_train_seconds=12 * 3600 // 3,  # 4h = 48 steps
        refit_cadence_seconds=2 * 3600,
        origin_stride_seconds=INTERVAL_SECONDS,
    )


def _make_summary(
    mean_pinball: float | None,
    *,
    evaluated: int = 20,
    covered: int = 19,
    abstained: int = 0,
    baseline_pinball: float | None = 1.0,
) -> BacktestEvaluationSummary:
    if evaluated == 0:
        return BacktestEvaluationSummary(
            total_slots=abstained, evaluated_slots=0, abstained_slots=abstained,
            covered_slots=0, missing_actual_slots=0, target_quantile=0.999,
            mean_pinball_kw=None, reference_mean_actual_kw=100.0 if abstained else None,
            mean_excess_kw=None, mean_shortfall_kw=None, max_shortfall_kw=None,
            mae_kw=None, rmse_kw=None, mean_bias_kw=None,
            baseline_pinball_kw=baseline_pinball, fallback_pinball_kw=baseline_pinball,
            compute=ComputeCost(fit_seconds=0.1, predict_seconds=0.2, peak_rss_mb=32.0),
        )
    assert mean_pinball is not None
    has_exc = covered < evaluated
    return BacktestEvaluationSummary(
        total_slots=evaluated + abstained, evaluated_slots=evaluated, abstained_slots=abstained,
        covered_slots=covered, missing_actual_slots=0, target_quantile=0.999,
        mean_pinball_kw=mean_pinball, reference_mean_actual_kw=100.0,
        mean_excess_kw=2.0, mean_shortfall_kw=0.5 if has_exc else 0.0,
        max_shortfall_kw=1.5 if has_exc else 0.0, mae_kw=2.5, rmse_kw=3.0, mean_bias_kw=1.0,
        baseline_pinball_kw=baseline_pinball, fallback_pinball_kw=mean_pinball,
        compute=ComputeCost(fit_seconds=0.5, predict_seconds=0.25, peak_rss_mb=64.0),
    )


class ModelsSnapshotCoreTest(unittest.TestCase):
    def test_verify_run_emits_valid_section_snapshot_contract(self) -> None:
        loader = make_diurnal_loader(T0, steps=96)
        spec = ExperimentSpec(
            name="verify_baseline",
            mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        clock = FakeClock(_NOW)
        runner = BacktestRunner(loader, forecaster_registry=build_test_registry(), clock=clock)
        run_result = runner.run(spec, run_id="run-verify-1")

        snap = build_models_snapshot(run_result, clock)
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap, allow_nan=False)))
        self.assertEqual(parsed.schema_version, MODELS_SCHEMA_VERSION)
        self.assertEqual(parsed.section_id, MODELS_SECTION_ID)
        self.assertEqual(parsed.category, SectionCategory(MODELS_CATEGORY))
        self.assertEqual(parsed.title, MODELS_TITLE)
        self.assertEqual(parsed.status, SectionStatus.OK)
        self.assertEqual(parsed.freshness_max_age_seconds, MODELS_FRESHNESS_SECONDS)
        self.assertEqual(len(parsed.history), 1)
        self.assertEqual(parsed.history[0].point_id, "run-verify-1-models")
        self.assertEqual(parsed.history[0].metrics["runId"], "run-verify-1")
        self.assertEqual(parsed.history[0].metrics["mode"], "verify")
        self.assertEqual(parsed.history[0].metrics["modelCount"], 1)
        self.assertIn(SERIES.canonical_id, parsed.history[0].metrics["bestPinballBySeries"])

        payload = snap["payload"]
        self.assertEqual(payload["schemaVersion"], 1)
        self.assertEqual(payload["timezone"], "America/Los_Angeles")
        self.assertEqual(payload["latestRun"]["runId"], "run-verify-1")
        self.assertEqual(payload["latestRun"]["specName"], "verify_baseline")
        self.assertEqual(payload["latestRun"]["mode"], "verify")
        self.assertEqual(payload["latestRun"]["seriesIds"], [SERIES.canonical_id])
        self.assertEqual(len(payload["leaderboard"]), 1)
        row = payload["leaderboard"][0]
        self.assertEqual(row["modelAlias"], "persistence")
        self.assertIsNone(row["savedArtifact"])
        self.assertIsNone(row["monteCarlo"])
        self.assertGreater(row["foldCount"], 0)
        self.assertEqual(payload["monteCarloDistributions"], [])
        self.assertEqual(payload["traces"], [])
        self.assertEqual(len(payload["recentRuns"]), 1)
        self.assertEqual(payload["recentRuns"][0]["runId"], "run-verify-1")

    def test_train_and_verify_includes_saved_artifact(self) -> None:
        loader = make_diurnal_loader(T0, steps=96)
        spec = ExperimentSpec(
            name="train_margin",
            mode=RunMode.TRAIN_AND_VERIFY,
            models=(
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("margin_a", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.3),)),
            ),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
            save_artifact_prefix="nightly",
        )
        clock = FakeClock(_NOW)
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalForecasterStore(Path(tmp) / "artifacts", build_test_registry())
            runner = BacktestRunner(loader, forecaster_registry=build_test_registry(), forecaster_store=store, clock=clock)
            run_result = runner.run(spec, run_id="run-train-1")

        snap = build_models_snapshot(run_result, clock)
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap, allow_nan=False)))
        self.assertEqual(parsed.status, SectionStatus.OK)
        by_alias = {row["modelAlias"]: row for row in snap["payload"]["leaderboard"]}
        self.assertIsNone(by_alias["persistence"]["savedArtifact"])
        art = by_alias["margin_a"]["savedArtifact"]
        self.assertIsNotNone(art)
        self.assertEqual(art["modelAlias"], "margin_a")
        self.assertEqual(art["seriesId"], SERIES.canonical_id)
        self.assertTrue(art["artifactId"].startswith("nightly-margin_a-"))
        self.assertIsNone(art["gcsUri"])

    def test_monte_carlo_emits_structured_distributions(self) -> None:
        loader = make_diurnal_loader(T0, steps=288 * 2)
        mc = MonteCarloSpec(
            calibration_start_utc=T0,
            calibration_end_utc=T0 + 288 * 2 * INTERVAL_SECONDS,
            duration_seconds=4 * 3600,
            generator="mstl_block_bootstrap",
            trials=3,
            seed_base=11,
        )
        spec = ExperimentSpec(
            name="mc_stress",
            mode=RunMode.MONTE_CARLO,
            models=(ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
            monte_carlo=mc,
        )
        clock = FakeClock(_NOW)
        runner = BacktestRunner(loader, forecaster_registry=build_test_registry(), clock=clock)
        run_result = runner.run(spec, run_id="run-mc-1")

        snap = build_models_snapshot(run_result, clock)
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap, allow_nan=False)))
        self.assertEqual(parsed.status, SectionStatus.OK)
        dists = snap["payload"]["monteCarloDistributions"]
        self.assertEqual(len(dists), 1)
        dist = dists[0]
        self.assertEqual(dist["modelAlias"], "persistence")
        self.assertEqual(dist["trialCount"], 3)
        self.assertIn("slaPassRatePct", dist)
        for metric_key in (
            "pinballKw", "normalizedPinballPct", "pinballSkillScore", "coveragePct",
            "meanExcessKw", "maxShortfallKw", "abstentionRatePct", "maeKw", "rmseKw",
        ):
            self.assertEqual(
                set(dist[metric_key].keys()),
                {"nValid", "mean", "std", "min", "p05", "p50", "p95", "max"},
            )
        row_mc = snap["payload"]["leaderboard"][0]["monteCarlo"]
        self.assertEqual(row_mc["trialCount"], 3)

    def test_leaderboard_ordering_puts_none_pinball_last_and_breaks_ties_by_alias(self) -> None:
        spec = ExperimentSpec(
            name="order_check",
            mode=RunMode.VERIFY,
            models=(
                ModelCandidateSpec("z_model", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("a_model", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("none_model", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("best_model", "persistence", ModelKind.DIRECT),
            ),
            series=(SERIES, _SERIES_B),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        results = (
            SeriesModelResult("none_model", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(None, evaluated=0, abstained=10)),
            SeriesModelResult("z_model", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.5)),
            SeriesModelResult("a_model", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.5)),
            SeriesModelResult("best_model", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.2)),
            SeriesModelResult("best_model", "persistence", "1", ModelKind.DIRECT, SERIES, 7200, 0.999, _make_summary(0.1)),
            SeriesModelResult("z_model", "persistence", "1", ModelKind.DIRECT, _SERIES_B, 3600, 0.999, _make_summary(0.8)),
        )
        run_result = BacktestRunResult("run-ord", spec, compute_spec_sha256(spec), T0, T0 + 60, results)
        snap = build_models_snapshot(run_result, FakeClock(_NOW))
        ordered = [(r["seriesId"], r["horizonSeconds"], r["modelAlias"]) for r in snap["payload"]["leaderboard"]]
        self.assertEqual(
            ordered,
            [
                (_SERIES_B.canonical_id, 3600, "z_model"),
                (SERIES.canonical_id, 3600, "best_model"),
                (SERIES.canonical_id, 3600, "a_model"),
                (SERIES.canonical_id, 3600, "z_model"),
                (SERIES.canonical_id, 3600, "none_model"),
                (SERIES.canonical_id, 7200, "best_model"),
            ],
        )
        self.assertAlmostEqual(snap["history"][0]["metrics"]["bestPinballBySeries"][SERIES.canonical_id], 0.1)

    def test_recent_runs_merges_deduplicates_caps_and_ignores_invalid_prior(self) -> None:
        spec = ExperimentSpec(
            name="recent_test",
            mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("m1", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        res = (SeriesModelResult("m1", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.3)),)
        run_result = BacktestRunResult("run-new", spec, compute_spec_sha256(spec), T0, T0 + 10, res)
        prior_runs = [
            {"runId": "run-new", "specName": "stale_duplicate"},
            {"runId": ""},  # invalid empty runId
            {"runId": "bad-nan", "bestMeanPinballKw": float("nan")},  # invalid non-finite
            *[{"runId": f"run-old-{i}", "specName": f"s-{i}"} for i in range(MAX_RECENT_RUNS + 5)],
        ]
        prev = {"payload": {"recentRuns": prior_runs}}
        snap = build_models_snapshot(run_result, FakeClock(_NOW), previous_snapshot=prev)
        recent = snap["payload"]["recentRuns"]
        self.assertEqual(len(recent), MAX_RECENT_RUNS)
        self.assertEqual(recent[0]["runId"], "run-new")
        self.assertEqual(recent[0]["specName"], "recent_test")
        self.assertEqual(recent[1]["runId"], "run-old-0")
        self.assertNotIn("bad-nan", [r["runId"] for r in recent])

    def test_write_models_snapshot_atomic_compact_and_rejects_nan(self) -> None:
        spec = ExperimentSpec(
            name="write_test",
            mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("m1", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        res = (
            SeriesModelResult(
                "m1", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.4),
                saved_artifact=SavedArtifactRecord("m1", SERIES.canonical_id, 3600, 0.999, "art-1", T0, "gs://b/a"),
            ),
        )
        run_result = BacktestRunResult("run-write", spec, compute_spec_sha256(spec), T0, T0 + 30, res)
        snap = build_models_snapshot(run_result, FakeClock(_NOW))
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "models" / "latest.json"
            written = write_models_snapshot(snap, out_path)
            self.assertEqual(written, out_path)
            raw = out_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            self.assertEqual(len(raw.splitlines()), 1)
            parsed = SectionSnapshot.from_dict(json.loads(raw))
            self.assertEqual(parsed.section_id, "models")

            bad = dict(snap)
            bad["payload"] = {"bad": float("inf")}
            with self.assertRaises(ValueError):
                write_models_snapshot(bad, out_path)
            for invalid_payload in ({1: "non_str_key"}, {"arr": [float("nan")]}, {"obj": object()}):
                bad["payload"] = invalid_payload
                with self.assertRaises(ValueError):
                    write_models_snapshot(bad, out_path)
            # Atomic rejection leaves original file untouched.
            self.assertEqual(out_path.read_text(encoding="utf-8"), raw)

    def test_empty_results_and_input_validation(self) -> None:
        spec = ExperimentSpec(
            name="empty_test",
            mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("m1", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        empty_run = BacktestRunResult("run-empty", spec, compute_spec_sha256(spec), T0, T0, ())
        snap = build_models_snapshot(empty_run, FakeClock(_NOW))
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap, allow_nan=False)))
        self.assertEqual(parsed.status, SectionStatus.PENDING)
        self.assertEqual(snap["payload"]["leaderboard"], [])
        self.assertEqual(snap["payload"]["latestRun"]["seriesIds"], [SERIES.canonical_id])

        with self.assertRaises(TypeError):
            build_models_snapshot("not_a_result", FakeClock(_NOW))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_models_snapshot(empty_run, "not_a_clock")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_models_snapshot(empty_run, FakeClock(_NOW), previous_snapshot=["bad"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            write_models_snapshot("not_a_mapping", Path("/tmp/unused.json"))  # type: ignore[arg-type]



if __name__ == "__main__":
    unittest.main()
