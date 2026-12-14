from __future__ import annotations

import json
import unittest
from pathlib import Path

from issue_agent.manual_step_github import GitHubManualStepClient
from issue_agent.manual_step_policy import MANUAL_STEP_LABEL
from issue_agent.tests.fakes import ScriptedGh

REPO = "wlindley/forecast"


class GitHubManualStepClientTest(unittest.TestCase):
    def test_comment_issue_uses_body_file_and_cleans_up(self) -> None:
        gh = ScriptedGh([""])
        GitHubManualStepClient(REPO, gh).comment_issue(175, "check failed\ndetails")
        self.assertEqual(gh.comment_bodies, ["check failed\ndetails"])
        self.assertEqual(gh.calls[0][:5], ["issue", "comment", "175", "-R", REPO])
        self.assertEqual(gh.calls[0][5], "--body-file")
        self.assertFalse(Path(gh.calls[0][6]).exists())

    def test_reopen_issue_calls_gh_issue_reopen(self) -> None:
        gh = ScriptedGh([""])
        GitHubManualStepClient(REPO, gh).reopen_issue(175)
        self.assertEqual(gh.calls, [["issue", "reopen", "175", "-R", REPO]])

    def test_create_manual_step_issue_ensures_label_and_parses_issue_number(self) -> None:
        gh = ScriptedGh(["", "https://github.com/wlindley/forecast/issues/188\n"])
        num = GitHubManualStepClient(REPO, gh).create_manual_step_issue(
            "Manual steps: update workflow", "body text", "wlindley"
        )
        self.assertEqual(num, 188)
        self.assertEqual(gh.calls[0][:4], ["label", "create", MANUAL_STEP_LABEL, "-R"])
        self.assertIn("--force", gh.calls[0])
        create_call = gh.calls[1]
        self.assertEqual(create_call[:4], ["issue", "create", "-R", REPO])
        self.assertEqual(create_call[create_call.index("--assignee") + 1], "wlindley")
        self.assertEqual(create_call[create_call.index("--label") + 1], MANUAL_STEP_LABEL)
        self.assertEqual(gh.comment_bodies, ["body text"])
        self.assertFalse(Path(create_call[create_call.index("--body-file") + 1]).exists())

    def test_create_manual_step_issue_rejects_unparseable_url(self) -> None:
        gh = ScriptedGh(["", "unexpected output"])
        with self.assertRaises(ValueError):
            GitHubManualStepClient(REPO, gh).create_manual_step_issue("Title", "Body", "wlindley")

    def test_open_manual_step_issue_for_source_deduplicates_without_prefix_collision(self) -> None:
        payload = json.dumps([
            {"number": 201, "body": "Triggered by: #420\n"},
            {"number": 205, "body": "Triggered by: #42\n"},
            {"number": 202, "body": "Triggered by: #42\n"},
        ])
        gh = ScriptedGh([payload, "[]"])
        client = GitHubManualStepClient(REPO, gh)
        self.assertEqual(client.open_manual_step_issue_for_source("#42"), 202)
        self.assertIn("--label", gh.calls[0])
        self.assertEqual(gh.calls[0][gh.calls[0].index("--state") + 1], "open")
        self.assertIsNone(client.open_manual_step_issue_for_source("#42"))


if __name__ == "__main__":
    unittest.main()
