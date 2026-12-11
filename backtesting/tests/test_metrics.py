"""Boundary unit tests for `backtesting.metrics`."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
import unittest

from backtesting.metrics import (
    ComputeCost,
    MetricRegistry,
    ScoringMetric,
    default_metric_registry,
)
from forecast_data import INTERVAL_SECONDS
from forecasting import EvaluatedSlot, evaluate_slots, pinball_loss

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
        self.assertEqual(registry.names, expected_names)
        self.assertFalse(registry.get("coverage_pct").lower_is_better)
        self.assertTrue(registry.get("pinball_kw").lower_is_better)

        # 3 evaluated (1 excess +10, 1 shortfall -10, 1 exact 0), 1 abstained, 1 missing actual.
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


if __name__ == "__main__":
    unittest.main()
