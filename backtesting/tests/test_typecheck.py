"""Static type-check gate (`mypy`) and public facade checks for `backtesting`."""
from __future__ import annotations

import unittest

import backtesting
from forecast_common.testing import assert_mypy_passes


class BacktestingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_backtesting(self) -> None:
        assert_mypy_passes(self, "backtesting")

    def test_public_facade_exports_all_symbols(self) -> None:
        self.assertIn("ExperimentSpec", backtesting.__all__)
        self.assertIn("build_folds", backtesting.__all__)
        for symbol in backtesting.__all__:
            self.assertTrue(hasattr(backtesting, symbol), symbol)


if __name__ == "__main__":
    unittest.main()
