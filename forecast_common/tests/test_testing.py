from __future__ import annotations

import math
import os
import subprocess
import unittest
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecast_common.clock import Clock
from forecast_common.testing import (
    CONSOLIDATED_MYPY_ENV,
    FakeClock,
    assert_bash_syntax_and_shellcheck,
    assert_mypy_passes,
    is_mypy_target_covered,
)


class _ScriptedRunner:
    def __init__(self, responses: Sequence[subprocess.CompletedProcess[str]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[str, ...], Path | None, dict[str, str] | None]] = []

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((tuple(cmd), cwd, env))
        return self._responses.pop(0)


class TestingHelpersTest(unittest.TestCase):
    def test_fake_clock_validates_and_advances_deterministically(self) -> None:
        start = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
        clock = FakeClock(start)
        self.assertIsInstance(clock, Clock)
        self.assertEqual(clock.now_utc(), start)
        self.assertEqual(clock.advance(7.5), start + timedelta(seconds=7.5))
        clock.set(datetime(2026, 12, 8, 14, 0, 0, tzinfo=timezone(timedelta(hours=1))))
        self.assertEqual(clock.now_utc(), datetime(2026, 12, 8, 13, 0, 0, tzinfo=timezone.utc))

        for bad_dt in (datetime(2026, 12, 8, 0, 0, 0),):
            with self.assertRaises(ValueError):
                FakeClock(bad_dt)
            with self.assertRaises(ValueError):
                clock.set(bad_dt)
        for bad_sec in (-0.1, True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                clock.advance(bad_sec)

    def test_assert_mypy_passes_succeeds_and_surfaces_failure(self) -> None:
        ok_runner = _ScriptedRunner([subprocess.CompletedProcess(["mypy"], 0, "", "")])
        assert_mypy_passes(self, ("pkg_a", "pkg_b"), mypypath="tools", run_cmd=ok_runner)
        cmd, _cwd, env = ok_runner.calls[0]
        self.assertEqual(cmd[-2:], ("pkg_a", "pkg_b"))
        self.assertIsNotNone(env)
        assert env is not None
        self.assertTrue(env["MYPYPATH"].startswith("tools"))

        fail_runner = _ScriptedRunner([subprocess.CompletedProcess(["mypy"], 1, "bad.py:1: error", "")])
        with self.assertRaisesRegex(AssertionError, "bad.py:1: error"):
            assert_mypy_passes(self, "pkg_a", run_cmd=fail_runner)
        with self.assertRaises(ValueError):
            assert_mypy_passes(self, (), run_cmd=ok_runner)

    def test_consolidated_mypy_coverage_check_is_fail_closed(self) -> None:
        self.assertFalse(is_mypy_target_covered("pkg_a", {}))
        self.assertTrue(is_mypy_target_covered("pkg_a", {CONSOLIDATED_MYPY_ENV: "pkg_a,pkg_b"}))
        self.assertTrue(is_mypy_target_covered(("pkg_a/", "pkg_b"), {CONSOLIDATED_MYPY_ENV: "pkg_a, pkg_b"}))
        self.assertFalse(is_mypy_target_covered(("pkg_a", "pkg_c"), {CONSOLIDATED_MYPY_ENV: "pkg_a,pkg_b"}))
        previous = os.environ.get(CONSOLIDATED_MYPY_ENV)
        os.environ[CONSOLIDATED_MYPY_ENV] = "nonexistent_pkg_xyz"
        try:
            assert_mypy_passes(self, "nonexistent_pkg_xyz")
            ok_runner = _ScriptedRunner([subprocess.CompletedProcess(["mypy"], 0, "", "")])
            assert_mypy_passes(self, "nonexistent_pkg_xyz", run_cmd=ok_runner)
            self.assertEqual(len(ok_runner.calls), 1)
        finally:
            if previous is None:
                os.environ.pop(CONSOLIDATED_MYPY_ENV, None)
            else:
                os.environ[CONSOLIDATED_MYPY_ENV] = previous

    def test_assert_bash_syntax_and_shellcheck_runs_both_and_skips_when_missing(self) -> None:
        scripts = [Path("/repo/infra/a.sh"), Path("/repo/infra/b.sh")]
        ok_runner = _ScriptedRunner([subprocess.CompletedProcess(["cmd"], 0, "", "") for _ in range(4)])
        assert_bash_syntax_and_shellcheck(
            self, scripts, run_cmd=ok_runner, which=lambda name: f"/usr/bin/{name}"
        )
        self.assertEqual([c[0][0] for c in ok_runner.calls], ["bash", "bash", "shellcheck", "shellcheck"])

        skip_runner = _ScriptedRunner([subprocess.CompletedProcess(["bash"], 0, "", "")])
        with self.assertRaises(unittest.SkipTest):
            assert_bash_syntax_and_shellcheck(
                self, [Path("/repo/infra/a.sh")], run_cmd=skip_runner, which=lambda _name: None
            )

        bad_runner = _ScriptedRunner([subprocess.CompletedProcess(["bash"], 2, "", "syntax error")])
        with self.assertRaisesRegex(AssertionError, "syntax error"):
            assert_bash_syntax_and_shellcheck(
                self, [Path("/repo/infra/a.sh")], run_cmd=bad_runner, which=lambda _name: "/usr/bin/shellcheck"
            )
        with self.assertRaises(ValueError):
            assert_bash_syntax_and_shellcheck(self, (), run_cmd=ok_runner)


if __name__ == "__main__":
    unittest.main()
