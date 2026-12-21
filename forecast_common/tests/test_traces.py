from __future__ import annotations

import math
import unittest

from forecast_common import (
    TRACE_DATA_DIR,
    build_trace_filename,
    build_trace_path,
    extract_trace_paths,
    include_detail_tail,
    round_kw,
    trace_bucket_seconds,
    trace_filename_from_path,
    validate_trace_filename,
    validate_trace_path,
)


class TraceHelpersTest(unittest.TestCase):

    def test_adaptive_bucket_seconds_and_detail_tail(self) -> None:
        self.assertEqual(trace_bucket_seconds(3600), 3600)
        self.assertTrue(include_detail_tail(3600))
        self.assertEqual(trace_bucket_seconds(7 * 86400), 7200)
        self.assertFalse(include_detail_tail(7 * 86400))
        self.assertEqual(trace_bucket_seconds(30 * 86400), 21600)
        self.assertFalse(include_detail_tail(30 * 86400))
        with self.assertRaises(ValueError):
            trace_bucket_seconds(0)

    def test_round_kw_precision_and_negative_zero(self) -> None:
        self.assertIsNone(round_kw(None))
        self.assertEqual(round_kw(12.346), 12.35)
        self.assertEqual(round_kw(1234.56), 1234.6)
        self.assertEqual(round_kw(-1234.56), -1234.6)
        zero = round_kw(-0.0001)
        self.assertEqual(zero, 0.0)
        self.assertFalse(math.copysign(1.0, zero or 0.0) < 0)
        with self.assertRaises(ValueError):
            round_kw(float("nan"))

    def test_build_and_validate_trace_paths_collision_free(self) -> None:
        f1 = build_trace_filename("active_model_1h", "nz_emi/region/West Coast (Westpower)")
        f2 = build_trace_filename("active_model_1h", "nz_emi/region/West Coast [Westpower]")
        self.assertNotEqual(f1, f2)
        self.assertEqual(validate_trace_filename(f1), f1)
        path = build_trace_path("models_1w", "chronos2", "nz_emi/region/Bay of Islands (Top Energy)")
        self.assertTrue(path.startswith(f"{TRACE_DATA_DIR}/models_1w--"))
        self.assertEqual(validate_trace_path(path), path)
        self.assertEqual(trace_filename_from_path(path), path.split("/", 2)[2])
        for bad in ("../evil.json", "data/traces/bad/sub.json", "data/traces/no_sep.json", "data/sections/a.json"):
            with self.assertRaises(ValueError):
                validate_trace_path(bad)

    def test_extract_trace_paths_deduplicates_and_validates(self) -> None:
        p1 = build_trace_path("active_model_1h", "heatpump/fleet_total")
        p2 = build_trace_path("models_1h", "persistence", "nz_emi/total/NZ")
        payload = {
            "series": [{"tracePath": p1}, {"tracePath": p1}, {"seriesId": "inline"}],
            "traces": [{"tracePath": p2}],
        }
        self.assertEqual(extract_trace_paths(payload), (p1, p2))
        with self.assertRaises(ValueError):
            extract_trace_paths({"series": [{"tracePath": "data/traces/../escape.json"}]})


if __name__ == "__main__":
    unittest.main()
