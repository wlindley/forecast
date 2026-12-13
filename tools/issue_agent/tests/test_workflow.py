"""Security and wiring invariants for .github/workflows/issue-agent.yml."""

import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "issue-agent.yml"


class IssueAgentWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.text = WORKFLOW.read_text()

    def test_no_pull_request_triggers(self):
        # Security invariant (design §3.1): pull_request* triggers can run fork code on the VM.
        self.assertIsNone(re.search(r"^\s*pull_request", self.text, re.MULTILINE))

    def test_gates_events_to_owner(self):
        self.assertIn("github.event.sender.login == 'wlindley'", self.text)

    def test_targets_self_hosted_runner_with_shared_concurrency(self):
        self.assertIn("runs-on: [self-hosted, forecast-agent]", self.text)
        self.assertIn("group: issue-agent", self.text)
        self.assertIn("cancel-in-progress: false", self.text)

    def test_concurrency_is_job_scoped(self):
        # Workflow-level concurrency runs before job-level `if:`, letting skipped
        # bot/third-party events evict a queued owner run from the 1-slot queue.
        self.assertIsNone(re.search(r"^concurrency:", self.text, re.MULTILINE))
        self.assertIsNotNone(re.search(r"^    concurrency:", self.text, re.MULTILINE))

    def test_uses_app_token_not_persisted_github_token(self):
        script = (WORKFLOW.parents[2] / "infra" / "workflows" / "issue-agent.sh").read_text()
        self.assertIn("persist-credentials: false", self.text)
        self.assertIn("bash infra/workflows/issue-agent.sh", self.text)
        self.assertIn("--app-config tools/issue_agent/app.json", script)
        self.assertIn('--agent-login "forecast-agent[bot]"', script)


if __name__ == "__main__":
    unittest.main()
