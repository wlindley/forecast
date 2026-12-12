"""Boundary tests for the main-branch ruleset (infra/github/ruleset-main.json).

The ruleset is applied by hand with `gh api` (see infra/github/README.md), so
these tests guard the settings that would silently break merging or PR
shepherding: the approval count (1), keeping approvals across trivial
conflict-resolution pushes (`dismiss_stale_reviews_on_push: false`), requiring
up-to-date branches before merge (`strict_required_status_checks_policy: true`),
and the required check name matching the CI job in tests.yml.
"""

import json
import os
import re
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RULESET = os.path.join(REPO, "infra", "github", "ruleset-main.json")
WORKFLOW = os.path.join(REPO, ".github", "workflows", "tests.yml")
GITHUB_ACTIONS_APP_ID = 15368


def load_rules():
    with open(RULESET) as f:
        return {rule["type"]: rule.get("parameters", {}) for rule in json.load(f)["rules"]}


def workflow_job_names():
    with open(WORKFLOW) as f:
        return re.findall(r"^    name: (\S+)$", f.read(), re.MULTILINE)


class RulesetTest(unittest.TestCase):
    def test_pull_request_needs_one_approval(self):
        self.assertEqual(load_rules()["pull_request"]["required_approving_review_count"], 1)

    def test_keeps_approvals_on_conflict_resolution_push(self):
        # Issue #82 Option A: shepherd conflict-resolution pushes must not strip owner approval.
        self.assertIs(load_rules()["pull_request"]["dismiss_stale_reviews_on_push"], False)

    def test_requires_up_to_date_branch_before_merge(self):
        # Issue #82: unit-tests must verify the combined commit with latest main before landing.
        self.assertIs(
            load_rules()["required_status_checks"]["strict_required_status_checks_policy"], True
        )

    def test_required_check_is_the_ci_job(self):
        checks = load_rules()["required_status_checks"]["required_status_checks"]
        self.assertEqual([c["context"] for c in checks], workflow_job_names())

    def test_required_check_must_come_from_github_actions(self):
        # Pinning the app stops a plain commit status with the same name from satisfying it.
        checks = load_rules()["required_status_checks"]["required_status_checks"]
        self.assertTrue(all(c["integration_id"] == GITHUB_ACTIONS_APP_ID for c in checks))

    def test_keeps_force_push_and_deletion_protection(self):
        self.assertTrue({"deletion", "non_fast_forward"} <= load_rules().keys())


if __name__ == "__main__":
    unittest.main()
