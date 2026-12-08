"""Boundary tests for `forecast_common.subprocess_util`."""
from __future__ import annotations

import subprocess
import unittest

from forecast_common.subprocess_util import RunCommand, format_process_error


class SubprocessUtilTest(unittest.TestCase):
    def test_format_process_error_prefers_stderr_then_stdout_then_exit_code(self) -> None:
        p_err = subprocess.CompletedProcess(args=["cmd"], returncode=2, stdout="out\n", stderr=" boom \n")
        self.assertEqual(format_process_error(p_err), "boom")

        p_out = subprocess.CompletedProcess(args=["cmd"], returncode=3, stdout=" only stdout \n", stderr="   ")
        self.assertEqual(format_process_error(p_out), "only stdout")

        p_empty = subprocess.CompletedProcess(args=["cmd"], returncode=7, stdout="", stderr="")
        self.assertEqual(format_process_error(p_empty), "exit 7")

        p_none: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
            args=["cmd"], returncode=1, stdout=None, stderr=None
        )
        self.assertEqual(format_process_error(p_none), "exit 1")

    def test_run_command_alias_accepts_subprocess_run(self) -> None:
        runner: RunCommand = subprocess.run
        self.assertIs(runner, subprocess.run)


if __name__ == "__main__":
    unittest.main()
