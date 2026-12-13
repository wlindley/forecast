from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ForecastDataTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecast_data(self) -> None:
        assert_mypy_passes(self, "forecast_data")


if __name__ == "__main__":
    unittest.main()
