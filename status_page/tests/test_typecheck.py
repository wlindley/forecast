"""Static type-check gate (`mypy`) for `status_page`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class StatusPageTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_status_page(self) -> None:
        assert_mypy_passes(self, "status_page")


if __name__ == "__main__":
    unittest.main()
