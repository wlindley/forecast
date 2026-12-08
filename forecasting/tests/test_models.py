"""Boundary tests for `forecasting.models` value types and validation invariants."""
from __future__ import annotations

import unittest

from forecasting.models import HistorySpec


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


if __name__ == "__main__":
    unittest.main()
