"""Static type-check gate (`mypy`) for `forecast_common`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ForecastCommonTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecast_common(self) -> None:
        assert_mypy_passes(self, "forecast_common")


if __name__ == "__main__":
    unittest.main()
