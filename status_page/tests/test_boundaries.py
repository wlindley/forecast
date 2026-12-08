"""Boundary unit tests for `status_page.boundaries.{clock,git}`."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from status_page.boundaries.clock import SystemClock
from status_page.boundaries.git import GitReadError, SubprocessGitReader
from status_page.tests.fakes import FakeClock, FakeRunCmd

FULL_SHA = "0123456789abcdef0123456789abcdef01234567"
SHORT_SHA = "0123456"


class ClockBoundaryTest(unittest.TestCase):
    def test_system_clock_returns_utc_datetime(self) -> None:
        now = SystemClock().now_utc()
        self.assertEqual(now.tzinfo, timezone.utc)

    def test_fake_clock_advances_deterministically(self) -> None:
        start = datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc)
        clock = FakeClock(start)
        clock.advance(90)
        self.assertEqual(clock.now_utc(), datetime(2026, 12, 8, 11, 1, 30, tzinfo=timezone.utc))


class SubprocessGitReaderTest(unittest.TestCase):
    def test_reads_and_normalizes_head_metadata(self) -> None:
        fake = FakeRunCmd(stdout=f"{FULL_SHA}\n{SHORT_SHA}\n2026-12-08T03:00:00-08:00\n")
        reader = SubprocessGitReader(run_cmd=fake)
        repo = Path("/tmp/example-repo")

        meta = reader.read_head(repo)

        self.assertEqual(meta.sha, FULL_SHA)
        self.assertEqual(meta.short_sha, SHORT_SHA)
        self.assertEqual(meta.commit_time, datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0][1], repo)

    def test_raises_git_read_error_on_nonzero_exit(self) -> None:
        reader = SubprocessGitReader(run_cmd=FakeRunCmd(returncode=128, stderr="not a git repo"))
        with self.assertRaises(GitReadError) as ctx:
            reader.read_head(Path("/tmp/not-a-repo"))
        self.assertIn("not a git repo", str(ctx.exception))

    def test_raises_git_read_error_on_os_error(self) -> None:
        reader = SubprocessGitReader(run_cmd=FakeRunCmd(exc=FileNotFoundError("git missing")))
        with self.assertRaises(GitReadError):
            reader.read_head(Path("/tmp/repo"))

    def test_raises_git_read_error_on_malformed_output(self) -> None:
        for bad_stdout in ("only-one-line\n", f"{FULL_SHA}\n{SHORT_SHA}\nnot-a-timestamp\n"):
            reader = SubprocessGitReader(run_cmd=FakeRunCmd(stdout=bad_stdout))
            with self.assertRaises(GitReadError):
                reader.read_head(Path("/tmp/repo"))


if __name__ == "__main__":
    unittest.main()
