from __future__ import annotations

import unittest

from forecast_data.volatility_models import (
    AGGREGATE_SUMMARY_MAX_SPAN,
    ENTITY_SUMMARY_MAX_SPAN,
    LevelSummaryQuery,
    SeriesVolatilityRow,
    summarize_level_rows,
)


def _row(
    key: str,
    *,
    expected_slots: int = 100,
    valid_slots: int = 100,
    is_embedded: bool = False,
    min_kw: float | None = 50.0,
    p50_kw: float | None = 100.0,
    mean_kw: float | None = 110.0,
    std_kw: float | None = 22.0,
    p95_kw: float | None = 150.0,
    p99_kw: float | None = 180.0,
    p999_kw: float | None = 200.0,
    max_kw: float | None = 220.0,
    step_5m_abs_p95_kw: float | None = 10.0,
    ramp_1h_up_p99_kw: float | None = 25.0,
    diff_24h_abs_p95_kw: float | None = 15.0,
) -> SeriesVolatilityRow:
    return SeriesVolatilityRow(
        key=key,
        label=key,
        is_embedded=is_embedded,
        expected_slots=expected_slots,
        valid_slots=valid_slots,
        max_gap_min=0.0,
        flat_5m_pct=1.0,
        neg_slot_pct=0.0,
        min_active_entities=1.0,
        max_active_entities=1.0,
        min_kw=min_kw,
        p50_kw=p50_kw,
        mean_kw=mean_kw,
        std_kw=std_kw,
        p95_kw=p95_kw,
        p99_kw=p99_kw,
        p999_kw=p999_kw,
        max_kw=max_kw,
        step_5m_abs_p95_kw=step_5m_abs_p95_kw,
        ramp_1h_up_p99_kw=ramp_1h_up_p99_kw,
        diff_24h_abs_p95_kw=diff_24h_abs_p95_kw,
        r_1h=0.9,
        r_24h=0.8,
        diurnal_r2=0.7,
    )


class VolatilityModelsTest(unittest.TestCase):
    def test_query_validation_enforces_levels_alignment_and_caps(self) -> None:
        q = LevelSummaryQuery("nz_emi", ("total", "island", "total"), 0, 86400)
        self.assertEqual(q.levels, ("total", "island"))
        with self.assertRaises(ValueError):
            LevelSummaryQuery("nz_emi", (), 0, 86400)
        with self.assertRaises(ValueError):
            LevelSummaryQuery("nz_emi", ("total",), 86400, 86400)
        with self.assertRaises(ValueError):
            LevelSummaryQuery("nz_emi", ("entity",), 0, ENTITY_SUMMARY_MAX_SPAN + 300)
        with self.assertRaises(ValueError):
            LevelSummaryQuery("nz_emi", ("region",), 0, AGGREGATE_SUMMARY_MAX_SPAN + 300)

    def test_derived_metrics_and_sign_guards(self) -> None:
        row = _row("OTA2201")
        self.assertAlmostEqual(row.completeness_pct, 100.0)
        self.assertAlmostEqual(row.load_factor or 0.0, 0.5)
        self.assertAlmostEqual(row.cv_5m or 0.0, 0.2)
        self.assertAlmostEqual(row.p95_to_p50 or 0.0, 1.5)
        self.assertAlmostEqual(row.p99_to_p50 or 0.0, 1.8)
        self.assertAlmostEqual(row.p999_to_p50 or 0.0, 2.0)
        self.assertAlmostEqual(row.peak_to_p50 or 0.0, 2.2)
        self.assertAlmostEqual(row.upper_tail_ratio or 0.0, 2.0)
        self.assertAlmostEqual(row.step_5m_abs_p95_pct or 0.0, 10.0)
        self.assertAlmostEqual(row.ramp_1h_up_p99_pct or 0.0, 25.0)
        self.assertAlmostEqual(row.diff_24h_abs_p95_pct or 0.0, 15.0)
        payload = row.to_dict()
        self.assertAlmostEqual(float(payload["upper_tail_ratio"]), 2.0)

        neg = _row("GEN1", min_kw=-50.0, p50_kw=-10.0, mean_kw=-5.0, p95_kw=10.0, p999_kw=30.0, max_kw=0.0)
        self.assertIsNone(neg.p95_to_p50)
        self.assertIsNone(neg.peak_to_p50)
        self.assertIsNone(neg.cv_5m)
        self.assertIsNone(neg.load_factor)
        self.assertIsNone(neg.ramp_1h_up_p99_pct)
        self.assertAlmostEqual(neg.upper_tail_ratio or 0.0, 2.0)

        flat = _row("FLAT", p50_kw=100.0, p95_kw=100.0, p999_kw=100.0)
        self.assertIsNone(flat.upper_tail_ratio)

    def test_summarize_level_rows_filters_bad_and_embedded_entities(self) -> None:
        rows = (
            _row("A", p50_kw=100.0, ramp_1h_up_p99_kw=10.0),
            _row("B", p50_kw=200.0, ramp_1h_up_p99_kw=60.0),
            _row("C", p50_kw=300.0, ramp_1h_up_p99_kw=120.0),
            _row("EMB", is_embedded=True, p50_kw=500.0, ramp_1h_up_p99_kw=500.0),
            _row("INC", valid_slots=50, expected_slots=100, p50_kw=50.0, ramp_1h_up_p99_kw=900.0),
            _row("NEG", p50_kw=-10.0, mean_kw=-5.0, max_kw=5.0),
        )
        ov = summarize_level_rows(rows, level="entity")
        self.assertEqual((ov.total_keys, ov.eligible_keys, ov.incomplete_keys, ov.neg_p50_keys, ov.embedded_keys), (6, 3, 1, 1, 1))
        self.assertAlmostEqual(ov.metrics["p50_kw"].median or 0.0, 200.0)
        self.assertAlmostEqual(ov.metrics["ramp_1h_up_p99_pct"].median or 0.0, 30.0)

        single = summarize_level_rows((_row("NZ", valid_slots=70, expected_slots=100, p50_kw=400.0),), level="total")
        self.assertEqual((single.total_keys, single.eligible_keys, single.incomplete_keys), (1, 0, 1))
        self.assertAlmostEqual(single.metrics["p50_kw"].median or 0.0, 400.0)


if __name__ == "__main__":
    unittest.main()
