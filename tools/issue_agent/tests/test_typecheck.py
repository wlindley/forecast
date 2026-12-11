"""Static type-check gate (`mypy`) for `tools/issue_agent` and `tools/run_tests.py`."""
from __future__ import annotations

import unittest

from forecast_common.testing import assert_mypy_passes


class ToolsTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_tools_issue_agent_and_run_tests(self) -> None:
        assert_mypy_passes(self, ("tools/issue_agent", "tools/boundaries.py", "tools/run_tests.py"), mypypath="tools")


if __name__ == "__main__":
    unittest.main()
