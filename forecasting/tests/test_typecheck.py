"""Static type-check gate (`mypy`) for `forecasting`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ForecastingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecasting(self) -> None:
        assert_mypy_passes(self, "forecasting")


if __name__ == "__main__":
    unittest.main()
