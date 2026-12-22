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
    format_run_markdown,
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
from backtesting.tests.fixtures import (
    SERIES,
    SERIES_HP,
    SERIES_NZ,
    T0,
    build_test_registry,
    make_diurnal_loader,
    make_multi_series_loader,
)

_NOW = datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc)
_SERIES_B = SeriesRef("heatpump", "fleet_total")


def _base_subset(steps: int = 96) -> HistorySubset:
    return HistorySubset(T0, T0 + steps * INTERVAL_SECONDS)


def _base_wf() -> WalkForwardPolicy:
    return WalkForwardPolicy(
        window_type="expanding",
        initial_train_seconds=12 * 3600 // 3,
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
    ref_mean_actual_kw: float = 100.0,
) -> BacktestEvaluationSummary:
    if evaluated == 0:
        return BacktestEvaluationSummary(
            total_slots=abstained, evaluated_slots=0, abstained_slots=abstained,
            covered_slots=0, missing_actual_slots=0, target_quantile=0.999,
            mean_pinball_kw=None, reference_mean_actual_kw=ref_mean_actual_kw if abstained else None,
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
        mean_pinball_kw=mean_pinball, reference_mean_actual_kw=ref_mean_actual_kw,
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
        loader = make_multi_series_loader(T0, steps=96)
        spec = ExperimentSpec(
            name="train_margin",
            mode=RunMode.TRAIN_AND_VERIFY,
            models=(
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("margin_a", "quantile_margin", ModelKind.TRAINABLE, params=(("scale", 0.3),)),
            ),
            series=(SERIES_HP, SERIES_NZ),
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
        rows = snap["payload"]["leaderboard"]
        margin_rows = [r for r in rows if r["modelAlias"] == "margin_a"]
        self.assertEqual(len(margin_rows), 2)
        self.assertTrue(all(r["savedArtifact"] is None for r in rows if r["modelAlias"] == "persistence"))
        art_hp, art_nz = margin_rows[0]["savedArtifact"], margin_rows[1]["savedArtifact"]
        self.assertIsNotNone(art_hp)
        self.assertEqual(art_hp, art_nz)
        self.assertEqual(art_hp["modelAlias"], "margin_a")
        self.assertEqual(art_hp["seriesId"], f"{SERIES_HP.canonical_id},{SERIES_NZ.canonical_id}")
        self.assertTrue(art_hp["artifactId"].startswith("nightly-margin_a-joint2-"))
        self.assertNotIn("gcsUri", art_hp)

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

    def test_best_result_and_summary_rank_by_normalized_pinball_across_load_scales(self) -> None:
        spec = ExperimentSpec(
            name="scale_rank",
            mode=RunMode.VERIFY,
            models=(
                ModelCandidateSpec("hp_model", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("nz_model", "seasonal_quantile", ModelKind.DIRECT),
                ModelCandidateSpec("abstained_model", "persistence", ModelKind.DIRECT),
            ),
            series=(SERIES_HP, SERIES_NZ),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        results = (
            SeriesModelResult(
                "hp_model", "persistence", "1", ModelKind.DIRECT, SERIES_HP, 3600, 0.999,
                _make_summary(0.05, ref_mean_actual_kw=25.0),
            ),
            SeriesModelResult(
                "nz_model", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES_NZ, 3600, 0.999,
                _make_summary(50.0, ref_mean_actual_kw=500_000.0),
            ),
            SeriesModelResult(
                "abstained_model", "persistence", "1", ModelKind.DIRECT, SERIES_HP, 3600, 0.999,
                _make_summary(None, evaluated=0, abstained=10),
            ),
        )
        run_result = BacktestRunResult("run-scale", spec, compute_spec_sha256(spec), T0, T0 + 60, results)
        snap = build_models_snapshot(run_result, FakeClock(_NOW))
        recent = snap["payload"]["recentRuns"][0]
        self.assertEqual(recent["bestModelAlias"], "nz_model")
        self.assertEqual(recent["bestSeriesId"], SERIES_NZ.canonical_id)
        self.assertAlmostEqual(recent["bestMeanPinballKw"], 50.0)
        self.assertIn("best: nz_model (wQL 0.010%, cov 95.0%)", snap["summary"])

    def test_best_model_ranks_by_balanced_geomean_wql_across_all_series(self) -> None:
        spec = ExperimentSpec(
            name="balanced_rank",
            mode=RunMode.VERIFY,
            models=(
                ModelCandidateSpec("knn_like", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("hedge_like", "seasonal_quantile", ModelKind.DIRECT),
            ),
            series=(SERIES_HP, SERIES_NZ),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        results = (
            SeriesModelResult("knn_like", "persistence", "1", ModelKind.DIRECT, SERIES_HP, 3600, 0.999, _make_summary(0.025, ref_mean_actual_kw=100.0)),
            SeriesModelResult("knn_like", "persistence", "1", ModelKind.DIRECT, SERIES_NZ, 3600, 0.999, _make_summary(0.006, ref_mean_actual_kw=100.0)),
            SeriesModelResult("hedge_like", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES_HP, 3600, 0.999, _make_summary(0.032, ref_mean_actual_kw=100.0)),
            SeriesModelResult("hedge_like", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES_NZ, 3600, 0.999, _make_summary(0.005, ref_mean_actual_kw=100.0)),
        )
        run_result = BacktestRunResult("run-bal", spec, compute_spec_sha256(spec), T0, T0 + 60, results)
        snap = build_models_snapshot(run_result, FakeClock(_NOW))
        self.assertEqual(snap["payload"]["recentRuns"][0]["bestModelAlias"], "knn_like")
        self.assertIn("best: knn_like (wQL 0.012%, cov 95.0%)", snap["summary"])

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
            {"runId": ""},
            {"runId": "bad-nan", "bestMeanPinballKw": float("nan")},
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
            self.assertNotIn("gcsUri", raw)
            self.assertNotIn("gs://", raw)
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


class ModelsSnapshotTraceTest(unittest.TestCase):
    def _dummy_run(self, predictions_path: str | None = None) -> BacktestRunResult:
        spec = ExperimentSpec(
            name="trace_spec",
            mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("cand_a", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
        )
        res = (SeriesModelResult("cand_a", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.4)),)
        return BacktestRunResult("run-trace", spec, compute_spec_sha256(spec), T0, T0 + 120, res, predictions_path)

    def test_streaming_csv_detail_cap_hourly_envelope_and_exceedance_truncation(self) -> None:
        start_ts = T0 + INTERVAL_SECONDS
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "predictions.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(PREDICTION_CSV_COLUMNS)
                for idx in range(400):
                    target_utc = start_ts + idx * INTERVAL_SECONDS
                    origin_utc = target_utc - 3600
                    actual = 800.0 + idx * 0.5
                    if idx < 300:
                        sf = (1.0 + idx * 0.1) if idx < 260 else (30.0 - (idx - 260) * 0.5)
                        pred_s = f"{actual - sf:.6f}"
                        act_s, cov_s = f"{actual:.6f}", "false"
                    elif idx < 350:
                        pred_s, act_s, cov_s = f"{actual + 10.0:.6f}", f"{actual:.6f}", "true"
                    elif idx < 390:
                        pred_s, act_s, cov_s = "", f"{actual:.6f}", "false"
                    elif idx == 390:
                        pred_s, act_s, cov_s = f"{actual + 1.0:.6f}", "", ""
                    else:
                        pred_s, act_s, cov_s = "", "", ""
                    writer.writerow((
                        "cand_a", SERIES.canonical_id, 3600, 0.999, "fold", 0,
                        origin_utc, target_utc, act_s, pred_s, f"{actual + 2.0:.6f}", cov_s, "0.100000",
                    ))
                writer.writerow((
                    "cand_a", SERIES.canonical_id, 3600, 0.999, "fold", 0,
                    T0 - 3600, T0, "700.000000", "710.000000", "710.000000", "true", "0.010000",
                ))

            snap = build_models_snapshot(self._dummy_run(), FakeClock(_NOW), predictions_csv_path=csv_path)
            serialized = json.dumps(snap, separators=(",", ":"), allow_nan=False)
            parsed = SectionSnapshot.from_dict(json.loads(serialized))
            self.assertEqual(parsed.status, SectionStatus.OK)
            self.assertLess(len(serialized), 120_000)

        traces = snap["payload"]["traces"]
        self.assertEqual(len(traces), 1)
        tr = traces[0]
        self.assertEqual((tr["seriesId"], tr["modelAlias"], tr["horizonSeconds"], tr["targetQuantile"]), (SERIES.canonical_id, "cand_a", 3600, 0.999))

        self.assertEqual(len(tr["detailTail"]), MAX_DETAIL_POINTS)
        detail_ts = [p["tsUtc"] for p in tr["detailTail"]]
        self.assertEqual(detail_ts, sorted(detail_ts))
        self.assertEqual(detail_ts[0], start_ts + 103 * INTERVAL_SECONDS)
        self.assertEqual(detail_ts[-1], start_ts + 390 * INTERVAL_SECONDS)

        self.assertEqual(tr["totalExceedances"], 300)
        self.assertTrue(tr["exceedancesTruncated"])
        self.assertEqual(len(tr["exceedances"]), MAX_EXCEEDANCE_MARKERS)
        exc_ts = [e["tsUtc"] for e in tr["exceedances"]]
        self.assertEqual(exc_ts, sorted(exc_ts))
        self.assertAlmostEqual(min(e["shortfallKw"] for e in tr["exceedances"]), 6.0, places=5)
        self.assertAlmostEqual(max(e["shortfallKw"] for e in tr["exceedances"]), 30.0, places=5)

        b0 = next(b for b in tr["hourly"] if b["bucketStartUtc"] == T0)
        self.assertEqual((b0["slotCount"], b0["exceedanceCount"], b0["abstainedCount"]), (12, 12, 0))
        self.assertAlmostEqual(b0["actualMinKw"], 800.0, places=5)
        self.assertAlmostEqual(b0["actualMaxKw"], 805.5, places=5)
        self.assertAlmostEqual(b0["actualMeanKw"], 802.8, places=5)
        self.assertAlmostEqual(b0["forecastAtMaxActualKw"], 803.4, places=5)
        self.assertEqual(tr["bucketSeconds"], 3600)
        self.assertTrue(all(b["slotCount"] <= 12 for b in tr["hourly"]))
        self.assertEqual(sum(b["abstainedCount"] for b in tr["hourly"]), 40)

        from backtesting.snapshot import split_models_traces
        slim, shards = split_models_traces(snap)
        self.assertEqual(len(shards), 1)
        stub = slim["payload"]["traces"][0]
        self.assertTrue(stub["tracePath"].startswith("data/traces/models--"))
        self.assertEqual((stub["detailTail"], stub["hourly"], stub["exceedances"]), ([], [], []))
        self.assertEqual(stub["totalExceedances"], 300)
        self.assertTrue(stub["exceedancesTruncated"])
        slim2, shards2 = split_models_traces(slim)
        self.assertEqual(shards2, {})
        self.assertEqual(slim2["payload"]["traces"][0]["tracePath"], stub["tracePath"])

    def test_runner_predictions_path_auto_loaded_for_verify_and_monte_carlo(self) -> None:
        loader = make_diurnal_loader(T0, steps=288 * 2)
        clock = FakeClock(_NOW)
        mc = MonteCarloSpec(
            calibration_start_utc=T0,
            calibration_end_utc=T0 + 288 * 2 * INTERVAL_SECONDS,
            duration_seconds=3 * 3600,
            generator="mstl_block_bootstrap",
            trials=3,
            seed_base=7,
        )
        spec = ExperimentSpec(
            name="mc_traces",
            mode=RunMode.MONTE_CARLO,
            models=(ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            series=(SERIES,),
            subset=_base_subset(96),
            walk_forward=_base_wf(),
            monte_carlo=mc,
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = BacktestRunner(loader, forecaster_registry=build_test_registry(), clock=clock)
            run_result = runner.run(spec, run_id="run-mc-trace", out_dir=Path(tmp) / "out")
            snap = build_models_snapshot(run_result, clock)

        traces = snap["payload"]["traces"]
        self.assertEqual(len(traces), 1)
        detail_ts = [p["tsUtc"] for p in traces[0]["detailTail"]]
        self.assertEqual(len(detail_ts), len(set(detail_ts)))
        self.assertTrue(all(b["slotCount"] <= 12 for b in traces[0]["hourly"]))

    def test_missing_empty_and_malformed_predictions_csv_handling(self) -> None:
        clock = FakeClock(_NOW)
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.csv"
            snap_missing = build_models_snapshot(self._dummy_run(str(missing)), clock)
            self.assertEqual(snap_missing["payload"]["traces"], [])

            empty_file = Path(tmp) / "empty.csv"
            empty_file.write_text("", encoding="utf-8")
            self.assertEqual(build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=empty_file)["payload"]["traces"], [])

            header_only = Path(tmp) / "header.csv"
            header_only.write_text(",".join(PREDICTION_CSV_COLUMNS) + "\n", encoding="utf-8")
            self.assertEqual(build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=header_only)["payload"]["traces"], [])

            bad_header = Path(tmp) / "bad_header.csv"
            bad_header.write_text("model_alias,series_id\ncand_a,s1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=bad_header)

            nan_csv = Path(tmp) / "nan.csv"
            nan_csv.write_text(
                ",".join(PREDICTION_CSV_COLUMNS) + "\n"
                f"cand_a,{SERIES.canonical_id},3600,0.999,fold,0,{T0},{T0 + 3600},NaN,100.0,100.0,false,0.1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=nan_csv)

            inf_q_csv = Path(tmp) / "inf_q.csv"
            inf_q_csv.write_text(
                ",".join(PREDICTION_CSV_COLUMNS) + "\n"
                f"cand_a,{SERIES.canonical_id},3600,inf,fold,0,{T0},{T0 + 3600},100.0,100.0,100.0,true,0.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=inf_q_csv)

            with self.assertRaises(TypeError):
                build_models_snapshot(self._dummy_run(), clock, predictions_csv_path=123)  # type: ignore[arg-type]


class ModelsSnapshotMergeAndMarkdownTest(unittest.TestCase):
    def _write_single_row_csv(self, path: Path, alias: str, target_utc: int, pred: float) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(PREDICTION_CSV_COLUMNS)
            w.writerow((alias, SERIES.canonical_id, 3600, 0.999, "fold", 0, target_utc - 3600, target_utc, "100.0", f"{pred:.2f}", "102.0", "true", "0.1"))

    def test_merge_leaderboard_upserts_rows_and_traces_on_matching_window(self) -> None:
        clock = FakeClock(_NOW)
        subset = _base_subset(96)
        spec1 = ExperimentSpec(
            name="full_run", mode=RunMode.VERIFY,
            models=(
                ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),
                ModelCandidateSpec("seasonal_quantile", "seasonal_quantile", ModelKind.DIRECT),
            ),
            series=(SERIES,), subset=subset, walk_forward=_base_wf(),
        )
        res1 = (
            SeriesModelResult("persistence", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.8)),
            SeriesModelResult("seasonal_quantile", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.4)),
        )
        spec2 = ExperimentSpec(
            name="incr_run", mode=RunMode.VERIFY,
            models=(
                ModelCandidateSpec("seasonal_quantile", "seasonal_quantile", ModelKind.DIRECT),
                ModelCandidateSpec("new_model", "persistence", ModelKind.DIRECT),
            ),
            series=(SERIES,), subset=subset, walk_forward=_base_wf(),
        )
        res2 = (
            SeriesModelResult("seasonal_quantile", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.2)),
            SeriesModelResult("new_model", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.6)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv1, csv2 = Path(tmp) / "p1.csv", Path(tmp) / "p2.csv"
            self._write_single_row_csv(csv1, "persistence", T0 + 3600, 105.0)
            self._write_single_row_csv(csv2, "new_model", T0 + 3600, 104.0)
            run1 = BacktestRunResult("run-full", spec1, compute_spec_sha256(spec1), T0, T0 + 60, res1, str(csv1))
            run2 = BacktestRunResult("run-incr", spec2, compute_spec_sha256(spec2), T0 + 100, T0 + 160, res2, str(csv2))
            snap1 = build_models_snapshot(run1, clock)
            snap2 = build_models_snapshot(run2, clock, previous_snapshot=snap1, merge_leaderboard=True)

        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap2, allow_nan=False)))
        self.assertEqual(parsed.status, SectionStatus.OK)
        self.assertEqual(snap2["payload"]["latestRun"]["subsetStartUtc"], subset.start_utc)
        self.assertEqual(snap2["payload"]["latestRun"]["subsetEndUtc"], subset.end_utc)
        lb = snap2["payload"]["leaderboard"]
        self.assertEqual([(r["modelAlias"], r["meanPinballKw"]) for r in lb], [("seasonal_quantile", 0.2), ("new_model", 0.6), ("persistence", 0.8)])
        self.assertEqual([t["modelAlias"] for t in snap2["payload"]["traces"]], ["new_model", "persistence"])
        self.assertEqual(snap2["history"][0]["metrics"]["modelCount"], 3)
        self.assertAlmostEqual(snap2["history"][0]["metrics"]["bestPinballBySeries"][SERIES.canonical_id], 0.2)
        self.assertIn("3 models · best: seasonal_quantile", snap2["summary"])
        self.assertEqual(snap2["payload"]["recentRuns"][0]["modelCount"], 2)

    def test_merge_leaderboard_skips_mismatched_legacy_and_monte_carlo_snapshots(self) -> None:
        clock = FakeClock(_NOW)
        spec_a = ExperimentSpec(
            name="a", mode=RunMode.VERIFY, models=(ModelCandidateSpec("m_a", "persistence", ModelKind.DIRECT),),
            series=(SERIES,), subset=_base_subset(96), walk_forward=_base_wf(),
        )
        spec_b = ExperimentSpec(
            name="b", mode=RunMode.VERIFY, models=(ModelCandidateSpec("m_b", "persistence", ModelKind.DIRECT),),
            series=(SERIES,), subset=HistorySubset(T0 + 3600, T0 + 96 * INTERVAL_SECONDS + 3600), walk_forward=_base_wf(),
        )
        run_a = BacktestRunResult("r-a", spec_a, compute_spec_sha256(spec_a), T0, T0 + 10, (
            SeriesModelResult("m_a", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.5)),
        ))
        run_b = BacktestRunResult("r-b", spec_b, compute_spec_sha256(spec_b), T0 + 20, T0 + 30, (
            SeriesModelResult("m_b", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.4)),
        ))
        snap_a = build_models_snapshot(run_a, clock)
        snap_diff = build_models_snapshot(run_b, clock, previous_snapshot=snap_a, merge_leaderboard=True)
        self.assertEqual([r["modelAlias"] for r in snap_diff["payload"]["leaderboard"]], ["m_b"])

        legacy = json.loads(json.dumps(snap_a))
        del legacy["payload"]["latestRun"]["subsetStartUtc"]
        snap_legacy = build_models_snapshot(run_a, clock, previous_snapshot=legacy, merge_leaderboard=True)
        self.assertEqual([r["modelAlias"] for r in snap_legacy["payload"]["leaderboard"]], ["m_a"])

        mc_prev = json.loads(json.dumps(snap_a))
        mc_prev["payload"]["latestRun"]["mode"] = "monte_carlo"
        run_c = BacktestRunResult("r-c", spec_a, compute_spec_sha256(spec_a), T0 + 30, T0 + 40, (
            SeriesModelResult("m_c", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.3)),
        ))
        snap_mc = build_models_snapshot(run_c, clock, previous_snapshot=mc_prev, merge_leaderboard=True)
        self.assertEqual([r["modelAlias"] for r in snap_mc["payload"]["leaderboard"]], ["m_c"])

        with self.assertRaises(TypeError):
            build_models_snapshot(run_a, clock, merge_leaderboard="yes")  # type: ignore[arg-type]

    def test_format_run_markdown_renders_table_reasons_and_na_values(self) -> None:
        spec = ExperimentSpec(
            name="md_spec", mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("seasonal_quantile", "seasonal_quantile", ModelKind.DIRECT),),
            series=(SERIES,), subset=_base_subset(96), walk_forward=_base_wf(),
        )
        run = BacktestRunResult("run-md", spec, compute_spec_sha256(spec), T0, T0 + 60, (
            SeriesModelResult("seasonal_quantile", "seasonal_quantile", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.25)),
            SeriesModelResult("abstained", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(None, evaluated=0, abstained=10)),
        ))
        md = format_run_markdown(
            run,
            selected_reasons={"seasonal_quantile": ("source_modified",)},
            skipped_models=("persistence",),
        )
        self.assertIn("### Backtest Summary — `run-md` (`verify`)", md)
        self.assertIn("Selected (incremental): `seasonal_quantile` (source_modified)", md)
        self.assertIn("Skipped (up-to-date): `persistence`", md)
        self.assertIn("| `seasonal_quantile` | `nz_emi/network/VECTOR` | 3600s | 0.999 | 0.2500 |", md)
        self.assertIn("| `abstained` | `nz_emi/network/VECTOR` | 3600s | 0.999 | n/a |", md)
        with self.assertRaises(TypeError):
            format_run_markdown("bad")  # type: ignore[arg-type]


    def test_snapshot_and_markdown_serialize_skipped_incompatible_models(self) -> None:
        from backtesting.engine import SkippedModelRecord

        spec = ExperimentSpec(
            name="skip_spec", mode=RunMode.VERIFY,
            models=(ModelCandidateSpec("persistence", "persistence", ModelKind.DIRECT),),
            series=(SERIES,), subset=_base_subset(96), walk_forward=_base_wf(), horizons_seconds=(604800,),
        )
        skip = SkippedModelRecord("flowstate_r1", "flowstate_r1", ModelKind.DIRECT, 604800, "exceeds cap")
        run = BacktestRunResult(
            "run-skip", spec, compute_spec_sha256(spec), T0, T0 + 60,
            (SeriesModelResult("persistence", "persistence", "1", ModelKind.DIRECT, SERIES, 604800, 0.999, _make_summary(0.3)),),
            skipped_models=(skip,),
        )
        from backtesting.snapshot import models_section_id

        snap = build_models_snapshot(run, FakeClock(_NOW), section_id=models_section_id(604800))
        self.assertEqual(snap["sectionId"], "models_1w")
        self.assertEqual(snap["payload"]["horizonSlug"], "1w")
        self.assertEqual(snap["payload"]["horizonSeconds"], 604800)
        expected = [{"modelAlias": "flowstate_r1", "modelName": "flowstate_r1", "modelKind": "direct", "horizonSeconds": 604800, "reason": "exceeds cap"}]
        self.assertEqual(snap["payload"]["skippedModels"], expected)
        self.assertEqual(snap["payload"]["latestRun"]["skippedModels"], expected)
        md = format_run_markdown(run)
        self.assertIn("Skipped (incompatible): `flowstate_r1` (604800s: exceeds cap)", md)

    def test_merge_and_carry_forward_strip_legacy_gcs_uri(self) -> None:
        clock = FakeClock(_NOW)
        subset = _base_subset(96)
        spec_old = ExperimentSpec(
            name="old", mode=RunMode.VERIFY, models=(ModelCandidateSpec("legacy_m", "persistence", ModelKind.DIRECT),),
            series=(SERIES,), subset=subset, walk_forward=_base_wf(),
        )
        run_old = BacktestRunResult("r-old", spec_old, compute_spec_sha256(spec_old), T0, T0 + 10, (
            SeriesModelResult(
                "legacy_m", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.5),
                saved_artifact=SavedArtifactRecord("legacy_m", SERIES.canonical_id, 3600, 0.999, "art-old", T0, None),
            ),
        ))
        legacy_prev = json.loads(json.dumps(build_models_snapshot(run_old, clock)))
        legacy_prev["payload"]["leaderboard"][0]["savedArtifact"]["gcsUri"] = "gs://private-bucket/old"
        spec_new = ExperimentSpec(
            name="new", mode=RunMode.VERIFY, models=(ModelCandidateSpec("fresh_m", "persistence", ModelKind.DIRECT),),
            series=(SERIES,), subset=subset, walk_forward=_base_wf(),
        )
        run_new = BacktestRunResult("r-new", spec_new, compute_spec_sha256(spec_new), T0 + 20, T0 + 30, (
            SeriesModelResult("fresh_m", "persistence", "1", ModelKind.DIRECT, SERIES, 3600, 0.999, _make_summary(0.4)),
        ))
        merged = build_models_snapshot(run_new, clock, previous_snapshot=legacy_prev, merge_leaderboard=True)
        carried = build_models_snapshot(run_new, clock, previous_snapshot=legacy_prev, failed_models=("legacy_m",))
        for snap in (merged, carried):
            raw = json.dumps(snap, allow_nan=False)
            self.assertNotIn("gcsUri", raw)
            self.assertNotIn("gs://", raw)
            legacy_row = next(r for r in snap["payload"]["leaderboard"] if r["modelAlias"] == "legacy_m")
            self.assertEqual(legacy_row["savedArtifact"]["artifactId"], "art-old")


if __name__ == "__main__":
    unittest.main()
