from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

from issue_agent.boundaries import StalePullRequestError
from issue_agent.shepherd_github import GitHubShepherdClient
from issue_agent.tests.fakes import ScriptedGh

REPO = "wlindley/forecast"
SHA = "a" * 40


def _gh_err(stderr: str) -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(1, ["gh"], output="", stderr=stderr)


class GitHubShepherdClientTest(unittest.TestCase):
    def test_merge_pr_uses_merge_commit_and_match_head_commit(self) -> None:
        gh = ScriptedGh([""])
        GitHubShepherdClient(REPO, gh).merge_pr(42, SHA)
        self.assertEqual(gh.calls, [
            ["pr", "merge", "42", "-R", REPO, "--merge", "--match-head-commit", SHA],
        ])

    def test_merge_pr_classifies_base_and_head_races_as_stale_and_propagates_others(self) -> None:
        for msg in ("Base branch was modified", "Pull request is not up to date", "Pull request was already merged"):
            with self.assertRaises(StalePullRequestError):
                GitHubShepherdClient(REPO, ScriptedGh([_gh_err(msg)])).merge_pr(42, SHA)
        with self.assertRaises(subprocess.CalledProcessError):
            GitHubShepherdClient(REPO, ScriptedGh([_gh_err("HTTP 500 internal error")])).merge_pr(42, SHA)

    def test_enable_auto_merge_falls_back_to_direct_merge_when_clean(self) -> None:
        gh = ScriptedGh([_gh_err("Pull request is in clean status"), ""])
        GitHubShepherdClient(REPO, gh).enable_auto_merge(42, SHA)
        self.assertEqual(gh.calls, [
            ["pr", "merge", "42", "-R", REPO, "--auto", "--merge", "--match-head-commit", SHA],
            ["pr", "merge", "42", "-R", REPO, "--merge", "--match-head-commit", SHA],
        ])

    def test_enable_auto_merge_handles_already_enabled_and_retries_head_mismatch(self) -> None:
        gh_already = ScriptedGh([_gh_err("Pull request is already set to auto-merge")])
        GitHubShepherdClient(REPO, gh_already, sleep=lambda _: None).enable_auto_merge(42, SHA)
        self.assertEqual(len(gh_already.calls), 1)

        sleeps: list[float] = []
        gh_retry = ScriptedGh([_gh_err("GraphQL: Expected head oid mismatch"), ""])
        GitHubShepherdClient(REPO, gh_retry, sleep=sleeps.append, retry_delay_s=0.5).enable_auto_merge(42, SHA)
        self.assertEqual(len(gh_retry.calls), 2)
        self.assertEqual(sleeps, [0.5])

        gh_exhaust = ScriptedGh([_gh_err("Head branch was modified"), _gh_err("Head branch was modified")])
        with self.assertRaises(StalePullRequestError):
            GitHubShepherdClient(REPO, gh_exhaust, sleep=lambda _: None, max_head_mismatch_retries=1).enable_auto_merge(42, SHA)

    def test_enable_auto_merge_propagates_unexpected_error(self) -> None:
        gh = ScriptedGh([_gh_err("Base branch policy prohibits merge")])
        with self.assertRaises(subprocess.CalledProcessError):
            GitHubShepherdClient(REPO, gh).enable_auto_merge(42, SHA)

    def test_disable_auto_merge_is_idempotent_when_already_disabled_and_raises_otherwise(self) -> None:
        gh_ok = ScriptedGh([_gh_err("Pull request auto-merge is not enabled")])
        GitHubShepherdClient(REPO, gh_ok).disable_auto_merge(42)
        self.assertEqual(gh_ok.calls, [["pr", "merge", "42", "-R", REPO, "--disable-auto"]])

        gh_fail = ScriptedGh([_gh_err("HTTP 500 internal error")])
        with self.assertRaises(subprocess.CalledProcessError):
            GitHubShepherdClient(REPO, gh_fail).disable_auto_merge(42)

    def test_approve_pr_writes_body_file_and_cleans_up(self) -> None:
        gh = ScriptedGh([""])
        GitHubShepherdClient(REPO, gh).approve_pr(42, "countersign\nbody")
        self.assertEqual(gh.comment_bodies, ["countersign\nbody"])
        self.assertEqual(gh.calls[0][:7], ["pr", "review", "42", "-R", REPO, "--approve", "--body-file"])
        self.assertFalse(Path(gh.calls[0][7]).exists())

    def test_comment_pr_writes_body_file_and_cleans_up(self) -> None:
        gh = ScriptedGh([""])
        GitHubShepherdClient(REPO, gh).comment_pr(42, "hello\nworld")
        self.assertEqual(gh.comment_bodies, ["hello\nworld"])
        self.assertEqual(gh.calls[0][:5], ["pr", "comment", "42", "-R", REPO])
        self.assertEqual(gh.calls[0][5], "--body-file")

    def test_fetch_failed_job_log_truncates_by_lines_and_bytes(self) -> None:
        raw_lines = "\n".join(f"line-{i:03d}-payload" for i in range(50))
        gh = ScriptedGh([raw_lines])
        tail = GitHubShepherdClient(REPO, gh).fetch_failed_job_log(999, max_lines=10, max_bytes=60)
        self.assertEqual(gh.calls, [["api", f"repos/{REPO}/actions/jobs/999/logs"]])
        self.assertLessEqual(len(tail.encode("utf-8")), 60)
        self.assertIn("line-049-payload", tail)
        self.assertNotIn("line-000-payload", tail)


if __name__ == "__main__":
    unittest.main()
