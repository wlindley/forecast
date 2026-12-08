"""Boundary tests for `forecasting.models` value types and validation invariants."""
from __future__ import annotations

import math
import unittest

from forecasting.models import CovariatePoint, HistoryPoint, HistorySpec, SeriesRef

T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (5m aligned)


class HistorySpecTest(unittest.TestCase):
    def test_valid_defaults_and_child_lookback(self) -> None:
        spec = HistorySpec()
        self.assertEqual(spec.lookback_seconds, 3600)
        self.assertEqual(spec.lookback_steps, 12)
        self.assertEqual(spec.effective_children_lookback_seconds, 0)

        with_children = HistorySpec(lookback_seconds=1800, covariates=("outside_temp_c",), include_children=True)
        self.assertEqual(with_children.effective_children_lookback_seconds, 1800)

        capped = HistorySpec(lookback_seconds=3600, include_children=True, children_lookback_seconds=600)
        self.assertEqual(capped.effective_children_lookback_seconds, 600)
        self.assertEqual(HistorySpec(lookback_seconds=0).lookback_steps, 0)
        self.assertEqual(HistorySpec.from_dict(capped.to_dict()), capped)

    def test_rejects_invalid_history_spec_fields(self) -> None:
        bad_cases = [
            dict(lookback_seconds=-300),
            dict(lookback_seconds=150),
            dict(lookback_seconds=True),
            dict(covariates="outside_temp_c"),
            dict(covariates=("BAD",)),
            dict(covariates=("a", "a")),
            dict(include_children=1),
            dict(include_children=False, children_lookback_seconds=300),
            dict(include_children=True, lookback_seconds=600, children_lookback_seconds=900),
            dict(include_children=True, children_lookback_seconds=-300),
            dict(include_children=True, children_lookback_seconds=100),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HistorySpec(**kwargs)  # type: ignore[arg-type]


class SeriesRefAndPointsTest(unittest.TestCase):
    def test_valid_series_refs_and_roundtrip(self) -> None:
        refs = [
            (SeriesRef("nz_emi", "total"), "nz_emi/total"),
            (SeriesRef("nz_emi", "network", "VECTOR"), "nz_emi/network/VECTOR"),
            (SeriesRef("nz_emi", "entity", "OTA2201"), "nz_emi/entity/OTA2201"),
            (SeriesRef("heatpump", "fleet_total"), "heatpump/fleet_total"),
            (SeriesRef("heatpump", "per_active_mean"), "heatpump/per_active_mean"),
            (SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0), f"heatpump/fixed_cohort/before:{T0}"),
        ]
        for ref, expected_id in refs:
            self.assertEqual(ref.canonical_id, expected_id)
            self.assertEqual(SeriesRef.from_dict(ref.to_dict()), ref)

    def test_rejects_invalid_series_refs(self) -> None:
        bad_cases = [
            dict(source="BAD", level="total"),
            dict(source="nz_emi", level="BAD"),
            dict(source="nz_emi", level="entity"),
            dict(source="nz_emi", level="entity", key=" "),
            dict(source="nz_emi", level="entity", key=" OTA "),
            dict(source="nz_emi", level="entity", key="OTA", cohort_before_utc=T0),
            dict(source="heatpump", level="fixed_cohort"),
            dict(source="heatpump", level="fixed_cohort", key="x", cohort_before_utc=T0),
            dict(source="heatpump", level="fixed_cohort", cohort_before_utc=T0 + 1),
            dict(source="heatpump", level="fleet_total", key="all"),
            dict(source="heatpump", level="per_active_mean", cohort_before_utc=T0),
            dict(source="nz_emi", level="network", key="V", cohort_before_utc=T0),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SeriesRef(**kwargs)  # type: ignore[arg-type]

    def test_history_and_covariate_point_invariants(self) -> None:
        self.assertEqual(HistoryPoint(T0, -5, 1).load_kw, -5.0)
        self.assertIsNone(HistoryPoint(T0, None, 0).load_kw)
        self.assertEqual(CovariatePoint(T0, 12).value, 12.0)
        for args in [
            (T0 + 1, 1.0, 1), (T0, None, 1), (T0, 1.0, 0),
            (T0, math.nan, 1), (T0, math.inf, 1), (T0, True, 1), (T0, 1.0, True),
        ]:
            with self.assertRaises(ValueError):
                HistoryPoint(*args)  # type: ignore[arg-type]
        for args in [(T0 + 1, 1.0), (T0, math.nan), (T0, True)]:
            with self.assertRaises(ValueError):
                CovariatePoint(*args)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
