"""Boundary tests for `backtesting.candidates` extraction and GCS candidate publishing."""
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
    evaluated: int = 300,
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

        # An explicit all-empty CalendarFilter is equivalent to unfiltered.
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

        # Multi-horizon + extra non-canonical series still extracts strictly canonical targets.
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


if __name__ == "__main__":
    unittest.main()
