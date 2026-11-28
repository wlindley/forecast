import json
import unittest

from issue_agent.github_source import GitHubSource
from issue_agent.thread import MARKER, Kind

OWNER, REPO = "wlindley", "wlindley/forecast"


def raw(number, body):
    """An issue/PR as `gh issue|pr list --json` returns it."""
    return {"number": number, "title": f"t{number}", "url": f"u{number}",
            "author": {"login": OWNER}, "body": body,
            "createdAt": "2026-01-01T00:00:00Z"}


def rest(body, minute, login=OWNER, when="created_at"):
    """A comment/review as the REST API returns it."""
    return {"user": {"login": login}, "body": body, when: f"2026-01-01T00:{minute:02d}:00Z"}


def review(body, minute, login=OWNER):
    return rest(body, minute, login, when="submitted_at")


class FakeGh:
    """Hand-written stand-in for the external `gh` CLI.

    `api` maps a REST path (without query) to its list of items; they come back
    as one page in `gh api --paginate --slurp` shape unless given as `pages`.
    """

    def __init__(self, issues=(), prs=(), api=None, pages=None):
        self.issues, self.prs, self.calls = issues, prs, []
        self.pages = {path: [items] for path, items in (api or {}).items()} | (pages or {})

    def __call__(self, args):
        self.calls.append(args)
        if args[0] == "api":
            return json.dumps(self.pages.get(args[-1].split("?")[0], [[]]))
        return json.dumps(list(self.issues if args[0] == "issue" else self.prs))


def source(**fake):
    return GitHubSource(REPO, OWNER, FakeGh(**fake))


class GitHubSourceTest(unittest.TestCase):
    def test_lists_only_open_threads_by_owner(self):
        fake = FakeGh()
        GitHubSource(REPO, OWNER, fake).pending()
        for call in (c for c in fake.calls if c[0] != "api"):
            self.assertEqual(call[call.index("--author") + 1], OWNER)
            self.assertEqual(call[call.index("--state") + 1], "open")

    def test_new_issue_is_pending(self):
        found = source(issues=[raw(2, "add X")]).pending()
        self.assertEqual([(t.kind, t.number) for t in found], [(Kind.ISSUE, 2)])

    def test_issue_with_agent_reply_last_is_not_pending(self):
        api = {f"repos/{REPO}/issues/2/comments": [rest(f"{MARKER} q?", 1)]}
        self.assertEqual(source(issues=[raw(2, "add X")], api=api).pending(), [])

    def test_comments_are_read_from_every_page(self):
        page1, page2 = [rest(f"{MARKER} q?", 1)], [rest("answer", 2)]
        fake = FakeGh(issues=[raw(2, "add X")],
                      pages={f"repos/{REPO}/issues/2/comments": [page1, page2]})
        self.assertEqual([t.number for t in GitHubSource(REPO, OWNER, fake).pending()], [2])
        api_call = next(c for c in fake.calls if c[0] == "api")
        self.assertIn("--paginate", api_call)
        self.assertIn("--slurp", api_call)

    def test_pr_not_opened_by_agent_is_ignored(self):
        api = {f"repos/{REPO}/issues/4/comments": [rest("fix", 1)]}
        self.assertEqual(source(prs=[raw(4, "manual PR")], api=api).pending(), [])

    def test_agent_pr_with_owner_review_is_pending(self):
        api = {f"repos/{REPO}/pulls/4/reviews": [review("rename", 5)]}
        found = source(prs=[raw(4, f"{MARKER} PR")], api=api).pending()
        self.assertEqual([(t.kind, t.number) for t in found], [(Kind.PULL_REQUEST, 4)])

    def test_empty_and_draft_reviews_are_ignored(self):
        draft = {"user": {"login": OWNER}, "body": "half-written", "submitted_at": None}
        api = {f"repos/{REPO}/pulls/4/reviews": [review("", 5), draft]}
        self.assertEqual(source(prs=[raw(4, f"{MARKER} PR")], api=api).pending(), [])

    def test_agent_pr_with_owner_inline_comment_is_pending(self):
        api = {f"repos/{REPO}/pulls/4/comments": [rest("nit", 5)]}
        found = source(prs=[raw(4, f"{MARKER} PR")], api=api).pending()
        self.assertEqual([t.number for t in found], [4])

    def test_agent_pr_with_owner_conversation_comment_is_pending(self):
        api = {f"repos/{REPO}/issues/4/comments": [rest("also do Y", 5)]}
        self.assertEqual([t.number for t in source(prs=[raw(4, f"{MARKER} PR")], api=api)
                          .pending()], [4])

    def test_untouched_agent_pr_is_not_pending(self):
        self.assertEqual(source(prs=[raw(4, f"{MARKER} PR")]).pending(), [])


if __name__ == "__main__":
    unittest.main()
