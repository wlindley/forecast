"""Boundary unit tests for `status_page.boundaries.{clock,git}`."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from status_page.boundaries.clock import SystemClock
from status_page.boundaries.git import GitReadError, SubprocessGitReader
from status_page.boundaries.git_history import SubprocessGitHistoryReader, parse_numstat_log
from status_page.boundaries.test_runner import SKIP_TESTS_ENV_VAR, SubprocessTestSuiteRunner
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


class SubprocessGitHistoryReaderTest(unittest.TestCase):
    def test_parses_numstat_including_binary_and_reads_merge_diff(self) -> None:
        numstat = f"COMMIT:{FULL_SHA}\t2026-12-08T10:00:00+00:00\n12\t3\ta.py\n-\t-\timg.png\n"
        parsed = parse_numstat_log(numstat)
        self.assertEqual(len(parsed), 1)
        self.assertEqual((parsed[0].files[0].added, parsed[0].files[1].is_binary), (12, True))

        def scripted(cmd: Sequence[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if "--is-shallow-repository" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="false\n", stderr="")
            if "--numstat" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=numstat, stderr="")
            if "--merges" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{FULL_SHA}\n{SHORT_SHA}\nMerge #1\n", stderr="")
            if "diff" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="+++ b/a.py\n@@ -1,0 +2,1 @@\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="2026-11-01T00:00:00+00:00\n", stderr="")

        snap = SubprocessGitHistoryReader(run_cmd=scripted).read_history(
            Path("/tmp/repo"), datetime(2026, 9, 9, tzinfo=timezone.utc)
        )
        self.assertFalse(snap.is_shallow)
        self.assertEqual(snap.oldest_commit_time, datetime(2026, 11, 1, tzinfo=timezone.utc))
        self.assertEqual(len(snap.commits_90d), 1)
        assert snap.latest_merge_diff is not None
        self.assertTrue(snap.latest_merge_diff.is_merge_commit)
        self.assertIn("+++ b/a.py", snap.latest_merge_diff.diff_text)


class SubprocessTestSuiteRunnerTest(unittest.TestCase):
    def test_skips_when_recursion_guard_env_is_set(self) -> None:
        snap = SubprocessTestSuiteRunner(env={SKIP_TESTS_ENV_VAR: "1"}).run(Path("/tmp/repo"))
        self.assertFalse(snap.available)
        self.assertIn("nested", snap.reason or "")

    def test_parses_report_and_coverage_json_and_sets_guard_in_child_env(self) -> None:
        seen_envs: list[dict[str, str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            (root / "tools" / "run_tests.py").write_text("# runner\n", encoding="utf-8")

            def scripted(cmd: Sequence[str], *, env: dict[str, str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                seen_envs.append(env)
                cov_out = Path(cmd[cmd.index("--coverage-json") + 1])
                rep_out = Path(cmd[cmd.index("--json-report") + 1])
                cov_out.write_text(json.dumps({
                    "meta": {"version": "7.6.10"},
                    "files": {"quality/schema.py": {
                        "executed_lines": [1, 2], "missing_lines": [3],
                        "executed_branches": [[2, 3]], "missing_branches": [[2, 4]],
                        "summary": {"num_statements": 3, "covered_lines": 2, "num_branches": 2, "covered_branches": 1},
                    }},
                }), encoding="utf-8")
                rep_out.write_text(json.dumps({
                    "ok": True, "totalTests": 12, "totalDurationSeconds": 1.5,
                    "suites": [{"startDir": "quality/tests", "testsRun": 12, "durationSeconds": 1.5, "passed": True}],
                    "coverage": {"available": True, "reason": None, "jsonPath": str(cov_out)},
                }), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            snap = SubprocessTestSuiteRunner(run_cmd=scripted, env={}).run(root)

        self.assertTrue(snap.available)
        self.assertEqual(seen_envs[0].get(SKIP_TESTS_ENV_VAR), "1")
        self.assertEqual(snap.coverage_version, "7.6.10")
        self.assertEqual(snap.coverage_files[0].branch_coverage_pct, 60.0)


if __name__ == "__main__":
    unittest.main()
