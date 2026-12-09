"""Static typecheck (`mypy`) contract test for `code_review`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class CodeReviewTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_code_review(self) -> None:
        assert_mypy_passes(self, "code_review")


if __name__ == "__main__":
    unittest.main()
