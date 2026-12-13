"""Boundary tests for `forecast_common.pricing`."""
from __future__ import annotations

import unittest

from forecast_common import (
    FALLBACK_RATE,
    RATE_TABLE_VERSION,
    ModelRates,
    TokenUsage,
    estimate_usd,
    model_family,
    rate_table_dict,
    rates_for_model,
)


class PricingTest(unittest.TestCase):
    def test_model_family_and_rates_resolution(self) -> None:
        self.assertEqual(RATE_TABLE_VERSION, "v1")
        self.assertEqual(model_family("claude-opus-4-6-thinking"), "opus")
        self.assertEqual(model_family("claude-sonnet-4-5"), "sonnet")
        self.assertEqual(model_family("claude-haiku-4-5"), "haiku")
        self.assertEqual(model_family("gemini-3-pro"), "gemini")
        self.assertEqual(model_family("unknown-model"), "other")
        self.assertEqual(model_family(None), "other")
        self.assertEqual(rates_for_model("unknown-model"), FALLBACK_RATE)
        self.assertEqual(rates_for_model("claude-opus-4-6").input_per_m, 15.0)
        table = rate_table_dict()
        self.assertEqual(set(table.keys()), {"opus", "sonnet", "haiku", "gemini", "other"})

    def test_token_usage_validation_and_estimate_usd(self) -> None:
        u1 = TokenUsage(input_tokens=1_000_000, output_tokens=500_000, cache_read_tokens=200_000)
        u2 = TokenUsage(input_tokens=500_000, output_tokens=100_000, cache_read_tokens=0)
        combined = u1.add(u2)
        self.assertEqual(combined.input_tokens, 1_500_000)
        self.assertEqual(combined.output_tokens, 600_000)
        self.assertEqual(combined.total_tokens, 2_100_000)
        # Opus: 0.8M * 15 + 0.2M * 1.5 + 0.5M * 75 = 12 + 0.3 + 37.5 = 49.8
        self.assertAlmostEqual(estimate_usd("claude-opus-4-6", u1), 49.8, places=6)
        # Cache read > input clamps non-cached input to 0.
        over_cached = TokenUsage(input_tokens=100_000, output_tokens=0, cache_read_tokens=200_000)
        self.assertAlmostEqual(estimate_usd("claude-sonnet-4-5", over_cached), 0.06, places=6)
        with self.assertRaises(ValueError):
            TokenUsage(input_tokens=-1)
        with self.assertRaises(ValueError):
            ModelRates(-1.0, 1.0, 0.1)


if __name__ == "__main__":
    unittest.main()
