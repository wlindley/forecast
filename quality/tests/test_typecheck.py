"""Static type-check gate (`mypy`) for the `quality` package.

User docs:
    Runs automatically as part of `python3 tools/run_tests.py` and
    `python3 -m unittest discover -s quality/tests -t .` so CI and local test
    runs verify static types across `quality/`.

Maintainer docs:
    Mirrors `status_page/tests/test_typecheck.py` flags (`--no-incremental
    --cache-dir <devnull>`) so `.mypy_cache` is never written into the tree.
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


class QualityTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_quality(self) -> None:
        cmd = [sys.executable, "-m", "mypy", *_MYPY_FLAGS, "quality"]
        result = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
        output = (result.stdout + result.stderr).strip()
        self.assertEqual(result.returncode, 0, f"mypy failed:\n{output}")


if __name__ == "__main__":
    unittest.main()
