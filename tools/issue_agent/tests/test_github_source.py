import json
import unittest

from issue_agent.github_source import GitHubSource
from issue_agent.thread import MARKER, Kind

OWNER, REPO = "wlindley", "wlindley/forecast"


def raw(number, body, comments=(), reviews=()):
    return {"number": number, "title": f"t{number}", "url": f"u{number}",
            "author": {"login": OWNER}, "body": body,
            "createdAt": "2026-01-01T00:00:00Z",
            "comments": list(comments), "reviews": list(reviews)}


def comment(body, minute, login=OWNER):
    return {"author": {"login": login}, "body": body,
            "createdAt": f"2026-01-01T00:{minute:02d}:00Z"}


class FakeGh:
    """Hand-written stand-in for the external `gh` CLI."""

    def __init__(self, issues=(), prs=(), inline=None):
        self.issues, self.prs, self.inline, self.calls = issues, prs, inline or {}, []

    def __call__(self, args):
        self.calls.append(args)
        if args[0] == "api":
            return json.dumps(self.inline.get(args[1], []))
        return json.dumps(list(self.issues if args[0] == "issue" else self.prs))


class GitHubSourceTest(unittest.TestCase):
    def test_lists_only_open_threads_by_owner(self):
        fake = FakeGh()
        GitHubSource(REPO, OWNER, fake).pending()
        for call in fake.calls:
            self.assertIn("--author", call)
            self.assertEqual(call[call.index("--author") + 1], OWNER)
            self.assertEqual(call[call.index("--state") + 1], "open")

    def test_new_issue_is_pending(self):
        found = GitHubSource(REPO, OWNER, FakeGh(issues=[raw(2, "add X")])).pending()
        self.assertEqual([(t.kind, t.number) for t in found], [(Kind.ISSUE, 2)])

    def test_issue_with_agent_reply_last_is_not_pending(self):
        issue = raw(2, "add X", [comment(f"{MARKER} q?", 1)])
        self.assertEqual(GitHubSource(REPO, OWNER, FakeGh(issues=[issue])).pending(), [])

    def test_pr_not_opened_by_agent_is_ignored(self):
        pr = raw(4, "manual PR", [comment("fix", 1)])
        self.assertEqual(GitHubSource(REPO, OWNER, FakeGh(prs=[pr])).pending(), [])

    def test_agent_pr_with_owner_review_is_pending(self):
        pr = raw(4, f"{MARKER} PR", reviews=[{"author": {"login": OWNER}, "body": "rename",
                                              "submittedAt": "2026-01-01T00:05:00Z"}])
        found = GitHubSource(REPO, OWNER, FakeGh(prs=[pr])).pending()
        self.assertEqual([(t.kind, t.number) for t in found], [(Kind.PULL_REQUEST, 4)])

    def test_agent_pr_with_owner_inline_comment_is_pending(self):
        inline = {f"repos/{REPO}/pulls/4/comments": [
            {"user": {"login": OWNER}, "body": "nit", "created_at": "2026-01-01T00:05:00Z"}]}
        pr = raw(4, f"{MARKER} PR", reviews=[{"author": {"login": OWNER}, "body": "",
                                              "submittedAt": "2026-01-01T00:06:00Z"}])
        found = GitHubSource(REPO, OWNER, FakeGh(prs=[pr], inline=inline)).pending()
        self.assertEqual([t.number for t in found], [4])

    def test_untouched_agent_pr_is_not_pending(self):
        pr = raw(4, f"{MARKER} PR")
        self.assertEqual(GitHubSource(REPO, OWNER, FakeGh(prs=[pr])).pending(), [])


if __name__ == "__main__":
    unittest.main()
