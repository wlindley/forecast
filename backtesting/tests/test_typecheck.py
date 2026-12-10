"""Static type-check gate (`mypy`) for `backtesting`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class BacktestingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_backtesting(self) -> None:
        assert_mypy_passes(self, "backtesting")


if __name__ == "__main__":
    unittest.main()
