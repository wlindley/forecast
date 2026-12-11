"""Boundary unit tests for `status_page.boundaries.git`."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from forecast_common.subprocess_util import RunCommand
from status_page.boundaries import (
    GitReadError,
    HistoryStore,
    HistoryStoreError,
    SubprocessGitReader,
    SubprocessRunner,
)
from status_page.boundaries.git_history import SubprocessGitHistoryReader, parse_numstat_log
from status_page.boundaries.test_runner import SKIP_TESTS_ENV_VAR, SubprocessTestSuiteRunner
from status_page.history_store import (
    HistoryStore as StoreHistoryStore,
    HistoryStoreError as StoreHistoryStoreError,
)
from status_page.tests.fakes import FakeRunCmd, InMemoryHistoryStore

FULL_SHA = "0123456789abcdef0123456789abcdef01234567"
SHORT_SHA = "0123456"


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


def _make_shallow_runner(head_root: str | None, *, git_path: str | None = ".git/shallow") -> RunCommand:
    def _run(cmd: Sequence[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "--is-shallow-repository" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="true\n", stderr="")
        if "--git-path" in cmd:
            return subprocess.CompletedProcess(cmd, 0 if git_path else 1, stdout=f"{git_path or ''}\n", stderr="")
        if "--max-parents=0" in cmd:
            return subprocess.CompletedProcess(cmd, 0 if head_root else 1, stdout=f"{head_root or ''}\n", stderr="")
        if "--numstat" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
    return _run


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

    def test_head_shallow_check_ignores_unrelated_shallow_orphan_branch(self) -> None:
        other_sha = "ffffffffffffffffffffffffffffffffffffffff"
        t0 = datetime(2026, 9, 9, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            shallow_file = repo / ".git" / "shallow"
            shallow_file.parent.mkdir(parents=True)
            shallow_file.write_text(f"{other_sha}\n", encoding="utf-8")

            self.assertFalse(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(FULL_SHA)).read_history(repo, t0).is_shallow)
            self.assertTrue(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(other_sha)).read_history(repo, t0).is_shallow)
            self.assertTrue(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(None)).read_history(repo, t0).is_shallow)
            self.assertTrue(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(FULL_SHA, git_path=None)).read_history(repo, t0).is_shallow)

            shallow_file.write_text("\n", encoding="utf-8")
            self.assertFalse(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(FULL_SHA)).read_history(repo, t0).is_shallow)

            shallow_file.unlink()
            self.assertTrue(SubprocessGitHistoryReader(run_cmd=_make_shallow_runner(FULL_SHA)).read_history(repo, t0).is_shallow)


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


class BoundariesFacadeTest(unittest.TestCase):
    def test_boundaries_facade_exports_history_and_subprocess_contracts(self) -> None:
        self.assertIs(HistoryStore, StoreHistoryStore)
        self.assertIs(HistoryStoreError, StoreHistoryStoreError)
        self.assertTrue(issubclass(InMemoryHistoryStore, HistoryStore))
        self.assertTrue(issubclass(FakeRunCmd, SubprocessRunner))


if __name__ == "__main__":
    unittest.main()
