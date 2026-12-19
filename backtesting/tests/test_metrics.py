from __future__ import annotations

from collections.abc import Sequence
import json
import math
import unittest

from backtesting.metrics import (
    BacktestEvaluationSummary,
    ComputeCost,
    MetricQuantiles,
    MetricRegistry,
    ScoringMetric,
    TrialDistributionSummary,
    aggregate_trial_summaries,
    default_metric_registry,
    summarize_backtest_slots,
)
from forecast_data import INTERVAL_SECONDS
from forecasting import EvaluatedSlot, evaluate_slots, pinball_loss, summarize_window

_BASE_UTC = 1_796_889_600
_HORIZON = 3600


def _make_slots(
    actuals: Sequence[float | None],
    preds: Sequence[float | None],
    *,
    quantile: float = 0.999,
) -> tuple[EvaluatedSlot, ...]:
    ts = tuple(_BASE_UTC + i * INTERVAL_SECONDS for i in range(len(actuals)))
    return evaluate_slots(
        ts,
        {t: a for t, a in zip(ts, actuals, strict=True)},
        {t: p for t, p in zip(ts, preds, strict=True)},
        horizon_seconds=_HORIZON,
        quantile=quantile,
    )


class _ExceedanceCountMetric(ScoringMetric):
    @property
    def name(self) -> str:
        return "exceedance_count"

    @property
    def lower_is_better(self) -> bool:
        return True

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        if not any(s.evaluated for s in slots):
            return None
        return float(sum(1 for s in slots if s.is_exceedance))


class _NonFiniteMetric(ScoringMetric):
    @property
    def name(self) -> str:
        return "non_finite_metric"

    @property
    def lower_is_better(self) -> bool:
        return True

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        return math.nan


class _BadDirectionMetric(ScoringMetric):
    @property
    def name(self) -> str:
        return "bad_direction"

    @property
    def lower_is_better(self) -> bool:
        return "yes"  # type: ignore[return-value]

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        return 0.0


class ComputeCostTest(unittest.TestCase):
    def test_defaults_coercion_and_json_round_trip(self) -> None:
        empty = ComputeCost()
        self.assertEqual((empty.fit_seconds, empty.predict_seconds, empty.peak_rss_mb), (0.0, 0.0, None))
        self.assertEqual(empty.total_seconds, 0.0)
        self.assertEqual(ComputeCost.from_dict({}), empty)

        cost = ComputeCost(fit_seconds=2, predict_seconds=0.5, peak_rss_mb=128)
        self.assertIsInstance(cost.fit_seconds, float)
        self.assertIsInstance(cost.peak_rss_mb, float)
        self.assertAlmostEqual(cost.total_seconds, 2.5)
        round_tripped = ComputeCost.from_dict(json.loads(json.dumps(cost.to_dict())))
        self.assertEqual(round_tripped, cost)

    def test_rejects_invalid_values_and_unknown_keys(self) -> None:
        for kwargs in (
            {"fit_seconds": -0.1},
            {"predict_seconds": math.nan},
            {"predict_seconds": math.inf},
            {"peak_rss_mb": -1.0},
            {"fit_seconds": True},
            {"peak_rss_mb": False},
        ):
            with self.assertRaises(ValueError):
                ComputeCost(**kwargs)
        with self.assertRaises(ValueError):
            ComputeCost.from_dict({"unknown": 1.0})
        with self.assertRaises(ValueError):
            ComputeCost.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]


class MetricRegistryTest(unittest.TestCase):
    def test_default_registry_scores_all_builtin_metrics_accurately(self) -> None:
        registry = default_metric_registry()
        expected_names = (
            "pinball_kw",
            "coverage_pct",
            "mae_kw",
            "rmse_kw",
            "mean_bias_kw",
            "mean_excess_kw",
            "mean_shortfall_kw",
            "conditional_shortfall_kw",
            "max_shortfall_kw",
        )
        self.assertTrue(set(expected_names).issubset(registry.names))
        self.assertEqual(len(registry.names), len(set(registry.names)))
        self.assertFalse(registry.get("coverage_pct").lower_is_better)
        self.assertTrue(registry.get("pinball_kw").lower_is_better)

        slots = _make_slots(
            actuals=(100.0, 100.0, -10.0, 100.0, None),
            preds=(110.0, 90.0, -10.0, None, 120.0),
        )
        scores = dict(registry.evaluate_all(slots))
        expected_pinball = (pinball_loss(110.0, 100.0) + pinball_loss(90.0, 100.0) + 0.0) / 3.0
        self.assertAlmostEqual(scores["pinball_kw"] or 0.0, expected_pinball, places=12)
        self.assertAlmostEqual(scores["coverage_pct"] or 0.0, (2 / 4) * 100.0, places=12)
        self.assertAlmostEqual(scores["mae_kw"] or 0.0, 20.0 / 3.0, places=12)
        self.assertAlmostEqual(scores["rmse_kw"] or 0.0, math.sqrt(200.0 / 3.0), places=12)
        self.assertAlmostEqual(scores["mean_bias_kw"] or 0.0, 0.0, places=12)
        self.assertAlmostEqual(scores["mean_excess_kw"] or 0.0, 10.0 / 3.0, places=12)
        self.assertAlmostEqual(scores["mean_shortfall_kw"] or 0.0, 10.0 / 3.0, places=12)
        self.assertAlmostEqual(scores["conditional_shortfall_kw"] or 0.0, 10.0, places=12)
        self.assertAlmostEqual(scores["max_shortfall_kw"] or 0.0, 10.0, places=12)

    def test_builtin_metrics_handle_empty_all_covered_and_all_abstained(self) -> None:
        registry = default_metric_registry()
        empty_scores = dict(registry.evaluate_all(()))
        self.assertTrue(all(v is None for v in empty_scores.values()))

        covered_slots = _make_slots(actuals=(50.0, -20.0), preds=(60.0, -15.0))
        cov_scores = dict(registry.evaluate_all(covered_slots))
        self.assertAlmostEqual(cov_scores["coverage_pct"] or 0.0, 100.0)
        self.assertEqual(cov_scores["mean_shortfall_kw"], 0.0)
        self.assertEqual(cov_scores["max_shortfall_kw"], 0.0)
        self.assertIsNone(cov_scores["conditional_shortfall_kw"])

        abstained_slots = _make_slots(actuals=(50.0, 60.0), preds=(None, None))
        abs_scores = dict(registry.evaluate_all(abstained_slots))
        self.assertEqual(abs_scores["coverage_pct"], 0.0)
        for key, val in abs_scores.items():
            if key != "coverage_pct":
                self.assertIsNone(val, key)

    def test_custom_registration_and_error_guards(self) -> None:
        registry = default_metric_registry()
        custom = _ExceedanceCountMetric()
        registry.register(custom)
        self.assertIs(registry.get("exceedance_count"), custom)
        slots = _make_slots(actuals=(100.0, 100.0), preds=(90.0, 110.0))
        self.assertEqual(dict(registry.evaluate_all(slots))["exceedance_count"], 1.0)

        with self.assertRaises(ValueError):
            registry.register(_ExceedanceCountMetric())
        with self.assertRaises(KeyError):
            registry.get("no_such_metric")
        with self.assertRaises(TypeError):
            registry.register("not-a-metric")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            registry.register(_BadDirectionMetric())

        bad_reg = MetricRegistry()
        bad_reg.register(_NonFiniteMetric())
        with self.assertRaises(ValueError):
            bad_reg.evaluate_all(slots)


class BacktestEvaluationSummaryTest(unittest.TestCase):
    def test_parity_with_forecasting_scoring_including_negative_loads(self) -> None:
        actuals = (100.0, 100.0, -10.0, -10.0, 50.0, None)
        preds = (110.0, 90.0, -5.0, -20.0, None, 80.0)
        slots = _make_slots(actuals, preds)
        end_utc = slots[-1].target_utc
        window = summarize_window(
            slots,
            window_key="30m",
            window_seconds=len(slots) * INTERVAL_SECONDS,
            end_utc=end_utc,
            reference_mean_actual_kw=46.0,
        )
        summary = summarize_backtest_slots(
            slots,
            reference_mean_actual_kw=46.0,
            custom_metrics=(_ExceedanceCountMetric(),),
            compute=ComputeCost(fit_seconds=1.25, predict_seconds=0.5, peak_rss_mb=64.0),
        )
        self.assertEqual(summary.total_slots, window.total_slots)
        self.assertEqual(summary.scored_slots, window.scored_slots)
        self.assertEqual(summary.evaluated_slots, window.evaluated_slots)
        self.assertEqual(summary.abstained_slots, window.abstained_slots)
        self.assertEqual(summary.missing_actual_slots, window.missing_actual_slots)
        self.assertEqual(summary.covered_slots, window.covered_slots)
        self.assertEqual(summary.exceedance_count, window.exceedance_count)
        self.assertAlmostEqual(summary.coverage_pct or 0.0, window.coverage_pct or 0.0, places=12)
        self.assertAlmostEqual(summary.abstention_rate_pct or 0.0, window.abstention_rate_pct or 0.0, places=12)
        self.assertAlmostEqual(summary.exceedance_rate_pct or 0.0, (2 / 5) * 100.0, places=12)
        self.assertAlmostEqual(summary.mean_pinball_kw or 0.0, window.mean_pinball_kw or 0.0, places=12)
        self.assertAlmostEqual(summary.normalized_pinball_pct or 0.0, window.normalized_pinball_pct or 0.0, places=12)
        self.assertAlmostEqual(summary.mean_excess_kw or 0.0, window.mean_excess_kw or 0.0, places=12)
        self.assertAlmostEqual(summary.max_shortfall_kw or 0.0, window.max_shortfall_kw or 0.0, places=12)
        self.assertAlmostEqual(summary.mean_shortfall_kw or 0.0, 5.0, places=12)
        self.assertAlmostEqual(summary.conditional_shortfall_kw or 0.0, 10.0, places=12)
        self.assertAlmostEqual(summary.mae_kw or 0.0, (10.0 + 10.0 + 5.0 + 10.0) / 4.0, places=12)
        self.assertAlmostEqual(summary.rmse_kw or 0.0, math.sqrt((100.0 + 100.0 + 25.0 + 100.0) / 4.0), places=12)
        self.assertAlmostEqual(summary.mean_bias_kw or 0.0, (10.0 - 10.0 + 5.0 - 10.0) / 4.0, places=12)
        self.assertEqual(summary.custom_metrics, (("exceedance_count", 2.0),))
        self.assertEqual(summary.custom_metrics_dict, {"exceedance_count": 2.0})

        rt = BacktestEvaluationSummary.from_dict(json.loads(json.dumps(summary.to_dict())))
        self.assertEqual(rt, summary)

    def test_anti_gaming_fallback_and_skill_score_semantics(self) -> None:
        actuals = (100.0, 100.0, 100.0, 500.0)
        baseline = _make_slots(actuals, (120.0, 120.0, 120.0, 120.0))

        gaming = _make_slots(actuals, (105.0, 105.0, 105.0, None))
        gaming_summary = summarize_backtest_slots(gaming, baseline_slots=baseline)
        self.assertAlmostEqual(gaming_summary.coverage_pct or 0.0, 75.0, places=12)
        self.assertAlmostEqual(gaming_summary.abstention_rate_pct or 0.0, 25.0, places=12)
        expected_fallback = (3 * pinball_loss(105.0, 100.0) + pinball_loss(120.0, 500.0)) / 4.0
        self.assertAlmostEqual(gaming_summary.fallback_pinball_kw or 0.0, expected_fallback, places=12)
        self.assertGreater(gaming_summary.fallback_pinball_kw or 0.0, (gaming_summary.mean_pinball_kw or 0.0) * 100.0)

        better = _make_slots(actuals, (105.0, 105.0, 105.0, 505.0))
        better_summary = summarize_backtest_slots(better, baseline_slots=baseline)
        self.assertGreater(better_summary.pinball_skill_score or 0.0, 0.0)
        self.assertAlmostEqual(better_summary.fallback_pinball_kw or 0.0, better_summary.mean_pinball_kw or 0.0, places=12)

        worse = _make_slots(actuals, (80.0, 80.0, 80.0, 80.0))
        worse_summary = summarize_backtest_slots(worse, baseline_slots=baseline)
        self.assertLess(worse_summary.pinball_skill_score or 0.0, 0.0)

        perfect_base = _make_slots(actuals, actuals)
        zero_base_summary = summarize_backtest_slots(better, baseline_slots=perfect_base)
        self.assertEqual(zero_base_summary.baseline_pinball_kw, 0.0)
        self.assertIsNone(zero_base_summary.pinball_skill_score)

    def test_empty_all_missing_all_abstained_and_non_positive_reference_edge_cases(self) -> None:
        empty = summarize_backtest_slots(())
        self.assertEqual((empty.total_slots, empty.scored_slots, empty.evaluated_slots), (0, 0, 0))
        for val in (
            empty.coverage_pct, empty.exceedance_rate_pct, empty.abstention_rate_pct,
            empty.mean_pinball_kw, empty.reference_mean_actual_kw, empty.normalized_pinball_pct,
            empty.mean_excess_kw, empty.mean_shortfall_kw, empty.conditional_shortfall_kw,
            empty.max_shortfall_kw, empty.mae_kw, empty.rmse_kw, empty.mean_bias_kw,
            empty.baseline_pinball_kw, empty.fallback_pinball_kw, empty.pinball_skill_score,
        ):
            self.assertIsNone(val)

        all_missing = summarize_backtest_slots(_make_slots((None, None), (10.0, 20.0)))
        self.assertEqual((all_missing.total_slots, all_missing.missing_actual_slots, all_missing.scored_slots), (2, 2, 0))
        self.assertIsNone(all_missing.coverage_pct)

        base = _make_slots((100.0, 200.0), (110.0, 190.0))
        all_abstained = summarize_backtest_slots(_make_slots((100.0, 200.0), (None, None)), baseline_slots=base)
        self.assertEqual((all_abstained.scored_slots, all_abstained.evaluated_slots, all_abstained.abstained_slots), (2, 0, 2))
        self.assertEqual(all_abstained.coverage_pct, 0.0)
        self.assertEqual(all_abstained.exceedance_rate_pct, 0.0)
        self.assertEqual(all_abstained.abstention_rate_pct, 100.0)
        self.assertIsNone(all_abstained.mean_pinball_kw)
        self.assertIsNone(all_abstained.pinball_skill_score)
        self.assertAlmostEqual(all_abstained.reference_mean_actual_kw or 0.0, 150.0, places=12)
        self.assertAlmostEqual(all_abstained.fallback_pinball_kw or 0.0, all_abstained.baseline_pinball_kw or 0.0, places=12)

        neg_ref = summarize_backtest_slots(_make_slots((-20.0, -10.0), (-15.0, -5.0)))
        self.assertAlmostEqual(neg_ref.reference_mean_actual_kw or 0.0, -15.0)
        self.assertAlmostEqual(neg_ref.reference_mean_abs_actual_kw or 0.0, 15.0)
        self.assertAlmostEqual(neg_ref.normalized_pinball_pct or 0.0, ((neg_ref.mean_pinball_kw or 0.0) / 15.0) * 100.0)

        zero_cross = summarize_backtest_slots(_make_slots((-100.0, 100.0), (-90.0, 110.0)))
        self.assertAlmostEqual(zero_cross.reference_mean_actual_kw or 0.0, 0.0)
        self.assertAlmostEqual(zero_cross.reference_mean_abs_actual_kw or 0.0, 100.0)
        self.assertAlmostEqual(zero_cross.normalized_pinball_pct or 0.0, ((zero_cross.mean_pinball_kw or 0.0) / 100.0) * 100.0)

        all_zero = summarize_backtest_slots(_make_slots((0.0, 0.0), (5.0, 5.0)))
        self.assertAlmostEqual(all_zero.reference_mean_abs_actual_kw or 0.0, 0.0)
        self.assertIsNone(all_zero.normalized_pinball_pct)

    def test_validation_rejects_inconsistent_counts_duplicates_and_bad_payloads(self) -> None:
        dup = EvaluatedSlot(_BASE_UTC, _BASE_UTC - _HORIZON, 10.0, 10.0)
        with self.assertRaises(ValueError):
            summarize_backtest_slots((dup, dup))
        with self.assertRaises(ValueError):
            summarize_backtest_slots((dup,), baseline_slots=(dup, dup))
        mismatched_base = EvaluatedSlot(_BASE_UTC, _BASE_UTC - _HORIZON, 99.0, 10.0)
        with self.assertRaises(ValueError):
            summarize_backtest_slots((dup,), baseline_slots=(mismatched_base,))
        with self.assertRaises(ValueError):
            summarize_backtest_slots((dup,), custom_metrics=(_ExceedanceCountMetric(), _ExceedanceCountMetric()))
        with self.assertRaises(ValueError):
            BacktestEvaluationSummary(
                total_slots=5, evaluated_slots=2, abstained_slots=1, covered_slots=2, missing_actual_slots=1,
                target_quantile=0.999, mean_pinball_kw=0.0, reference_mean_actual_kw=10.0,
                mean_excess_kw=0.0, mean_shortfall_kw=0.0, max_shortfall_kw=0.0,
                mae_kw=0.0, rmse_kw=0.0, mean_bias_kw=0.0,
            )
        with self.assertRaises(ValueError):
            BacktestEvaluationSummary.from_dict({"unknown": 1})
        with self.assertRaises(ValueError):
            summarize_backtest_slots((), target_quantile=1.0)
        with self.assertRaises(TypeError):
            summarize_backtest_slots(["not-a-slot"])  # type: ignore[list-item]

        ts0, ts1 = _BASE_UTC, _BASE_UTC + INTERVAL_SECONDS
        model_slots = (
            EvaluatedSlot(ts0, ts0 - _HORIZON, 100.0, None),
            EvaluatedSlot(ts1, ts1 - _HORIZON, 100.0, 105.0),
        )
        sparse_base = (EvaluatedSlot(ts0, ts0 - _HORIZON, 100.0, None),)
        sparse_summary = summarize_backtest_slots(model_slots, baseline_slots=sparse_base)
        self.assertIsNone(sparse_summary.baseline_pinball_kw)
        self.assertAlmostEqual(sparse_summary.fallback_pinball_kw or 0.0, sparse_summary.mean_pinball_kw or 0.0, places=12)

    def test_summary_dataclass_invariants_and_bad_from_dict_fields(self) -> None:
        base_kwargs: dict[str, object] = {
            "total_slots": 2, "evaluated_slots": 2, "abstained_slots": 0, "covered_slots": 1,
            "missing_actual_slots": 0, "target_quantile": 0.999, "mean_pinball_kw": 1.0,
            "reference_mean_actual_kw": 100.0, "mean_excess_kw": 1.0, "mean_shortfall_kw": 1.0,
            "max_shortfall_kw": 2.0, "mae_kw": 2.0, "rmse_kw": 3.0, "mean_bias_kw": 0.0,
        }
        invalid_overrides: tuple[dict[str, object], ...] = (
            {"covered_slots": 3},
            {"evaluated_slots": 0, "abstained_slots": 2, "covered_slots": 0},
            {"mean_pinball_kw": None},
            {"mean_shortfall_kw": 3.0, "max_shortfall_kw": 2.0},
            {"covered_slots": 2, "mean_shortfall_kw": 0.5, "max_shortfall_kw": 1.0},
            {"mae_kw": 4.0, "rmse_kw": 3.0},
            {"custom_metrics": [("a", 1.0)]},
            {"custom_metrics": (("a",),)},
            {"custom_metrics": (("a", 1.0), ("a", 2.0))},
            {"compute": "not-compute"},
        )
        for override in invalid_overrides:
            with self.assertRaises(ValueError):
                BacktestEvaluationSummary(**{**base_kwargs, **override})  # type: ignore[arg-type]

        bad_payload = BacktestEvaluationSummary(**base_kwargs).to_dict()  # type: ignore[arg-type]
        bad_payload["custom_metrics"] = ["not", "a", "mapping"]
        with self.assertRaises(ValueError):
            BacktestEvaluationSummary.from_dict(bad_payload)


class TrialDistributionSummaryTest(unittest.TestCase):
    def _make_trial(
        self,
        *,
        pinball: float | None,
        covered: int,
        evaluated: int = 100,
        abstained: int = 0,
        missing: int = 0,
        ref_mean: float | None = 100.0,
        baseline_pinball: float | None = 2.0,
        excess: float | None = 5.0,
        max_shortfall: float | None = 1.0,
        mae: float | None = 5.0,
        rmse: float | None = 6.0,
        quantile: float = 0.99,
    ) -> BacktestEvaluationSummary:
        mean_sf = 0.0 if (evaluated > 0 and covered == evaluated) else (0.5 if evaluated > 0 else None)
        max_sf = 0.0 if (evaluated > 0 and covered == evaluated) else (max_shortfall if evaluated > 0 else None)
        return BacktestEvaluationSummary(
            total_slots=evaluated + abstained + missing,
            evaluated_slots=evaluated,
            abstained_slots=abstained,
            covered_slots=covered,
            missing_actual_slots=missing,
            target_quantile=quantile,
            mean_pinball_kw=pinball if evaluated > 0 else None,
            reference_mean_actual_kw=ref_mean,
            mean_excess_kw=excess if evaluated > 0 else None,
            mean_shortfall_kw=mean_sf,
            max_shortfall_kw=max_sf,
            mae_kw=mae if evaluated > 0 else None,
            rmse_kw=rmse if evaluated > 0 else None,
            mean_bias_kw=1.0 if evaluated > 0 else None,
            baseline_pinball_kw=baseline_pinball,
        )

    def test_exact_quantiles_sla_pass_rate_and_json_round_trip(self) -> None:
        trials = tuple(
            self._make_trial(
                pinball=float(i + 1),
                covered=cov,
                excess=float(10 + i),
                max_shortfall=float(i + 1),
                mae=float(2 * (i + 1)),
                rmse=float(3 * (i + 1)),
            )
            for i, cov in enumerate((98, 99, 99, 100, 100))
        )
        dist = aggregate_trial_summaries(trials)
        self.assertEqual(dist.trial_count, 5)
        self.assertAlmostEqual(dist.target_quantile, 0.99)
        self.assertAlmostEqual(dist.sla_target_coverage_pct, 99.0)
        self.assertEqual(dist.sla_pass_count, 4)
        self.assertAlmostEqual(dist.sla_pass_rate_pct, 80.0, places=12)

        pb = dist.mean_pinball_kw
        self.assertEqual(pb.n_valid, 5)
        self.assertAlmostEqual(pb.mean or 0.0, 3.0, places=12)
        self.assertAlmostEqual(pb.std or 0.0, math.sqrt(2.0), places=12)
        self.assertAlmostEqual(pb.min or 0.0, 1.0, places=12)
        self.assertAlmostEqual(pb.p05 or 0.0, 1.2, places=12)
        self.assertAlmostEqual(pb.p50 or 0.0, 3.0, places=12)
        self.assertAlmostEqual(pb.p95 or 0.0, 4.8, places=12)
        self.assertAlmostEqual(pb.max or 0.0, 5.0, places=12)

        self.assertAlmostEqual(dist.pinball_skill_score.p50 or 0.0, -0.5, places=12)
        self.assertAlmostEqual(dist.normalized_pinball_pct.p50 or 0.0, 3.0, places=12)
        self.assertAlmostEqual(dist.coverage_pct.min or 0.0, 98.0, places=12)
        self.assertAlmostEqual(dist.mean_excess_kw.p50 or 0.0, 12.0, places=12)
        self.assertAlmostEqual(dist.max_shortfall_kw.max or 0.0, 3.0, places=12)
        self.assertAlmostEqual(dist.abstention_rate_pct.max or 0.0, 0.0, places=12)
        self.assertAlmostEqual(dist.mae_kw.p50 or 0.0, 6.0, places=12)
        self.assertAlmostEqual(dist.rmse_kw.p50 or 0.0, 9.0, places=12)

        custom_sla = aggregate_trial_summaries(trials, sla_target_coverage_pct=100.0)
        self.assertEqual(custom_sla.sla_pass_count, 2)
        self.assertAlmostEqual(custom_sla.sla_pass_rate_pct, 40.0, places=12)

        rt = TrialDistributionSummary.from_dict(json.loads(json.dumps(dist.to_dict())))
        self.assertEqual(rt, dist)

    def test_partial_none_all_none_and_single_trial_aggregations(self) -> None:
        valid_trial = self._make_trial(pinball=1.5, covered=100, baseline_pinball=None)
        missing_trial = self._make_trial(
            pinball=None, covered=0, evaluated=0, abstained=0, missing=10, ref_mean=None, baseline_pinball=None
        )
        dist = aggregate_trial_summaries((valid_trial, missing_trial))
        self.assertEqual(dist.trial_count, 2)
        self.assertEqual(dist.sla_pass_count, 1)
        self.assertAlmostEqual(dist.sla_pass_rate_pct, 50.0)
        self.assertEqual(dist.mean_pinball_kw.n_valid, 1)
        self.assertEqual(dist.mean_pinball_kw.std, 0.0)
        self.assertEqual(dist.mean_pinball_kw.min, 1.5)
        self.assertEqual(dist.mean_pinball_kw.max, 1.5)
        self.assertEqual(dist.pinball_skill_score, MetricQuantiles(0, None, None, None, None, None, None, None))
        rt_empty_q = MetricQuantiles.from_dict(json.loads(json.dumps(dist.pinball_skill_score.to_dict())))
        self.assertEqual(rt_empty_q, dist.pinball_skill_score)

    def test_aggregation_and_quantile_validation_errors(self) -> None:
        t1 = self._make_trial(pinball=1.0, covered=99, quantile=0.99)
        t2 = self._make_trial(pinball=1.0, covered=99, quantile=0.95)
        with self.assertRaises(ValueError):
            aggregate_trial_summaries(())
        with self.assertRaises(TypeError):
            aggregate_trial_summaries(["not-a-summary"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            aggregate_trial_summaries((t1, t2))
        with self.assertRaises(ValueError):
            aggregate_trial_summaries((t1,), sla_target_coverage_pct=101.0)
        with self.assertRaises(ValueError):
            MetricQuantiles(0, 1.0, None, None, None, None, None, None)
        with self.assertRaises(ValueError):
            MetricQuantiles(1, 1.0, -0.1, 1.0, 1.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            MetricQuantiles(2, 2.0, 0.5, 3.0, 1.0, 2.0, 2.5, 3.0)
        with self.assertRaises(ValueError):
            MetricQuantiles(1, None, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            MetricQuantiles(2, 5.0, 0.5, 1.0, 1.0, 2.0, 3.0, 3.0)
        with self.assertRaises(ValueError):
            MetricQuantiles.from_dict({"n_valid": 0})
        with self.assertRaises(ValueError):
            TrialDistributionSummary.from_dict({"unknown": 1})

        q_ok = MetricQuantiles(1, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        q_too_many = MetricQuantiles(2, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            TrialDistributionSummary(1, 0.99, 99.0, 2, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok)
        with self.assertRaises(ValueError):
            TrialDistributionSummary(1, 0.99, 99.0, 1, "bad", q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TrialDistributionSummary(1, 0.99, 99.0, 1, q_too_many, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok, q_ok)


if __name__ == "__main__":
    unittest.main()
