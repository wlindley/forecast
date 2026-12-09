"""Static type-check gate (`mypy`) for the `forecast_data` package.

User docs:
    Runs automatically as part of `python3 tools/run_tests.py` and
    `python3 -m unittest discover -s forecast_data/tests -t .` so CI and local
    test runs enforce `abc.ABC` method signatures and static types.

Maintainer docs:
    Delegates to `forecast_common.testing.assert_mypy_passes` so mypy flags and
    zero-cache invocation stay single-sourced across packages.
"""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ForecastDataTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecast_data(self) -> None:
        assert_mypy_passes(self, "forecast_data")


if __name__ == "__main__":
    unittest.main()
