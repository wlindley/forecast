"""Static typecheck (`mypy`) contract test for `mutation_testing`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class MutationTestingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_mutation_testing(self) -> None:
        assert_mypy_passes(self, "mutation_testing")


if __name__ == "__main__":
    unittest.main()
