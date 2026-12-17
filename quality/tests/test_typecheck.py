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
        covered = {
            item.strip().strip("/")
            for item in os.environ.get("FORECAST_CONSOLIDATED_MYPY_TARGETS", "").split(",")
            if item.strip()
        }
        if "quality" in covered:
            return
        cmd = [sys.executable, "-m", "mypy", *_MYPY_FLAGS, "quality"]
        result = subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
        output = (result.stdout + result.stderr).strip()
        self.assertEqual(result.returncode, 0, f"mypy failed:\n{output}")


if __name__ == "__main__":
    unittest.main()
