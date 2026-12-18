from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from issue_agent.post_merge_manual_step import (
    parse_merged_event_pr_number,
    run_post_merge_manual_step,
)
from issue_agent.post_merge_manual_step_policy import (
    ManualStepIssueRef,
    MergedPullRequest,
    extract_manual_step_exemption,
    extract_post_merge_sections,
    extract_referenced_issue_numbers,
    plan_post_merge_manual_step,
)
from issue_agent.post_merge_runbook import match_manual_step_action
from issue_agent.tests.fakes import FakePostMergeGitHub


class PostMergeManualStepPolicyTest(unittest.TestCase):
    def test_match_manual_step_action_flags_only_non_auto_deployed_infra(self) -> None:
        expected = {
            "infra/setup-vm.sh": "setup-vm",
            "infra/agents-vm/bootstrap.sh": "setup-vm",
            "infra/agents-vm/ops-agent-config.yaml": "setup-vm",
            "infra/deploy/setup.sh": "deploy-setup",
            "infra/deploy/forecast_deploy/deployer.py": "deploy-setup",
            "infra/forecast-backtest/setup.sh": "backtest-setup",
            "infra/forecast-backtest/systemd/forecast-backtest.slice": "backtest-setup",
            "infra/forecast-data/setup.sh": "forecast-data-setup",
            "infra/forecast-data/lib.sh": "forecast-data-setup",
            "infra/budget-guard/main.py": "budget-guard",
            "infra/webhook-dispatch/handler.py": "webhook-dispatch",
            "infra/github/ruleset-main.json": "github-ruleset",
            "infra/status-page/enable-pages.sh": "status-page-setup",
            "infra/status-page/install-agents-vm-snapshots.sh": "status-page-setup",
        }
        for path, key in expected.items():
            action = match_manual_step_action(path)
            self.assertIsNotNone(action, f"expected action for {path}")
            assert action is not None
            self.assertEqual(action.key, key)

        ignored = (
            "forecast_data/state.py",
            "infra/forecast-data/systemd/forecast-data-backup.service",
            "infra/workflows/tests.sh",
            "infra/VM_SETUP.md",
            "infra/deploy/tests/test_deployer.py",
            "infra/forecast-backtest/tests/test_setup.py",
            "infra/agents-vm/tests/test_scripts.py",
            "infra/budget-guard/tests/test_guard.py",
            "infra/webhook-dispatch/tests/test_webhook.py",
            "infra/github/tests/test_ruleset.py",
            ".github/workflows/tests.yml",
            "README.md",
        )
        for path in ignored:
            self.assertIsNone(match_manual_step_action(path), f"unexpected action for {path}")

    def test_extract_post_merge_sections_ignores_fences_and_pre_merge_headings(self) -> None:
        body = (
            "## Summary\nAdds cleaner.\n\n"
            "```markdown\n## Post-merge steps\nNot real\n```\n\n"
            "### Pre-merge steps\nAlready handled before merge.\n\n"
            "### Post-merge VM step\nRun `forecast_data.cli sanitize --source heatpump`.\n\n"
            "## Verification\nAll tests pass.\n"
        )
        sections = extract_post_merge_sections(body)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0][0], "Post-merge VM step")
        self.assertIn("sanitize --source heatpump", sections[0][1])
        self.assertNotIn("All tests pass", sections[0][1])

    def test_exemption_and_referenced_issue_parsing(self) -> None:
        self.assertEqual(
            extract_manual_step_exemption("Note\n<!-- manual-step: none: comment-only edit -->"),
            "comment-only edit",
        )
        self.assertIsNone(extract_manual_step_exemption("<!-- manual-step: none -->"))
        self.assertEqual(
            extract_referenced_issue_numbers("Fixes #175\nManual-step tracked in #242\nRef #999"),
            frozenset({175, 242}),
        )

    def test_plan_deduplicates_actions_and_skips_when_already_tracked_or_exempt(self) -> None:
        pr = MergedPullRequest(
            239,
            "fix(infra): persist default ACL",
            "## Summary\nAdd default ACL.\n",
            ("infra/forecast-backtest/setup.sh", "infra/forecast-backtest/lib.sh"),
        )
        plan = plan_post_merge_manual_step(pr, ())
        self.assertTrue(plan.should_create)
        self.assertEqual(len(plan.actions), 1)
        self.assertIn("<!-- forecast-agent -->", plan.body)
        self.assertIn("<!-- forecast-agent:manual-step -->", plan.body)
        self.assertIn("Triggered by: #239", plan.body)
        self.assertIn("infra/forecast-backtest/setup.sh", plan.body)

        vm_pr = MergedPullRequest(
            250,
            "infra: update vm and deploy setup",
            "",
            ("infra/setup-vm.sh", "infra/deploy/setup.sh", "infra/forecast-backtest/setup.sh"),
        )
        vm_plan = plan_post_merge_manual_step(vm_pr, ())
        self.assertEqual([a.key for a in vm_plan.actions], ["setup-vm"])

        existing = (ManualStepIssueRef(242, "Triggered by: #239\n## Steps\n...", "open"),)
        skipped_existing = plan_post_merge_manual_step(pr, existing)
        self.assertFalse(skipped_existing.should_create)
        self.assertEqual(skipped_existing.matched_issue, 242)

        exempt_pr = MergedPullRequest(
            251,
            "refactor(infra): tidy setup script",
            "<!-- manual-step: none: no host behavior change -->",
            ("infra/deploy/setup.sh",),
        )
        skipped_exempt = plan_post_merge_manual_step(exempt_pr, ())
        self.assertFalse(skipped_exempt.should_create)
        self.assertEqual(skipped_exempt.exemption_reason, "no host behavior change")

    def test_runner_creates_and_cross_links_issue_and_skips_unmerged_events(self) -> None:
        pr = MergedPullRequest(
            234,
            "infra: add forecast_current.pth",
            "## Post-merge VM step\nRun `sudo bash infra/deploy/setup.sh`.",
            ("infra/deploy/setup.sh", "infra/deploy/forecast_deploy/deployer.py"),
        )
        client = FakePostMergeGitHub(pr=pr, next_issue_number=241)
        out = io.StringIO()
        res = run_post_merge_manual_step(234, client, owner="wlindley", out=out)
        self.assertEqual(res.created_issue, 241)
        self.assertEqual(len(client.created), 1)
        self.assertEqual(client.created[0][2], "wlindley")
        self.assertEqual(client.comments, [(234, "Tracked post-merge manual steps in #241.")])
        self.assertIn("created #241", out.getvalue())

        plain_client = FakePostMergeGitHub(
            pr=MergedPullRequest(237, "fix: sqlite", "Plain fix", ("forecast_data/state.py",)),
        )
        plain_res = run_post_merge_manual_step(237, plain_client, owner="wlindley", out=io.StringIO())
        self.assertIsNone(plain_res.created_issue)
        self.assertEqual(plain_client.calls, ["pr:237"])

        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "event.json"
            ev.write_text(json.dumps({"pull_request": {"number": 244, "merged": False}}), encoding="utf-8")
            self.assertIsNone(parse_merged_event_pr_number(ev))
            ev.write_text(json.dumps({"pull_request": {"number": 244, "merged": True}}), encoding="utf-8")
            self.assertEqual(parse_merged_event_pr_number(ev), 244)


if __name__ == "__main__":
    unittest.main()
