"""Static type-check gate (`mypy`) for `infra/deploy/forecast_deploy`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ForecastDeployTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecast_deploy(self) -> None:
        assert_mypy_passes(self, "infra/deploy/forecast_deploy", mypypath="infra/deploy")


if __name__ == "__main__":
    unittest.main()
