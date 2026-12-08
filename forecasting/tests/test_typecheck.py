"""Static type-check gate (`mypy`) for the `forecasting` package.

User docs:
    Runs automatically as part of `python3 tools/run_tests.py` and
    `python3 -m unittest discover -s forecasting/tests -t .` so CI and local
    test runs enforce `abc.ABC` method signatures and static types.

Maintainer docs:
    Uses `--no-incremental --cache-dir <devnull>` to avoid leaving `.mypy_cache`
    files in the working tree, and `--follow-imports=silent` so `forecasting`
    type-checks against `forecast_data` signatures without coupling its gate to
    errors inside sibling packages.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MYPY_FLAGS: tuple[str, ...] = (
    "--no-incremental",
    "--cache-dir",
    os.devnull,
    "--follow-imports=silent",
    "--ignore-missing-imports",
    "--check-untyped-defs",
    "--warn-unused-ignores",
    "--warn-redundant-casts",
    "--strict-equality",
)


class ForecastingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_forecasting(self) -> None:
        cmd = [sys.executable, "-m", "mypy", *_MYPY_FLAGS, "forecasting"]
        result = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
        output = (result.stdout + result.stderr).strip()
        self.assertEqual(result.returncode, 0, f"mypy failed:\n{output}")


if __name__ == "__main__":
    unittest.main()
