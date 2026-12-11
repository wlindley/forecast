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



if __name__ == "__main__":
    unittest.main()
