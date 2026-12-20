from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from forecast_common.subprocess_util import (
    RunCommand,
    format_cli_error,
    format_process_error,
    run_in_process_group,
)


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _wait_for_pid_file(path: Path, deadline_s: float = 5.0) -> int:
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        if path.is_file():
            raw = path.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                return int(raw)
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for pid file {path}")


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

    def test_format_cli_error_surfaces_called_process_stderr_stdout_and_bytes(self) -> None:
        err_stderr = subprocess.CalledProcessError(1, ["gcloud", "storage", "ls"], output="out", stderr="snap-confine denied\n")
        self.assertIn("snap-confine denied", format_cli_error(err_stderr))
        self.assertIn("returned non-zero exit status 1", format_cli_error(err_stderr))

        err_stdout = subprocess.CalledProcessError(1, ["gcloud"], output="quota exceeded\n", stderr="  ")
        self.assertIn("quota exceeded", format_cli_error(err_stdout))

        err_bytes = subprocess.CalledProcessError(2, ["gcloud"], stderr=b"byte stderr\n")
        self.assertIn("byte stderr", format_cli_error(err_bytes))

        err_empty = subprocess.CalledProcessError(1, ["gcloud"], output="", stderr="")
        self.assertEqual(format_cli_error(err_empty), str(err_empty))

        self.assertEqual(format_cli_error(ValueError("bad arg")), "bad arg")

    def test_run_command_alias_accepts_subprocess_run(self) -> None:
        runner: RunCommand = subprocess.run
        self.assertIs(runner, subprocess.run)
        pg_runner: RunCommand = run_in_process_group
        self.assertIs(pg_runner, run_in_process_group)

    def test_run_in_process_group_returns_output_and_enforces_check_and_text(self) -> None:
        ok = run_in_process_group((sys.executable, "-c", "print('hi')"))
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "hi"))
        with self.assertRaises(subprocess.CalledProcessError):
            run_in_process_group((sys.executable, "-c", "import sys; sys.exit(3)"), check=True)
        with self.assertRaises(ValueError):
            run_in_process_group((sys.executable, "-c", "pass"), text=False)

    def test_run_in_process_group_kills_grandchild_processes_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            child_code = (
                "import pathlib, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
                "time.sleep(60)"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_in_process_group((sys.executable, "-c", child_code), timeout=0.6)
            grandchild_pid = _wait_for_pid_file(pid_file, deadline_s=1.0)
            deadline = time.monotonic() + 2.0
            while _pid_is_alive(grandchild_pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(_pid_is_alive(grandchild_pid))


if __name__ == "__main__":
    unittest.main()
