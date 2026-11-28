import io
import json
import unittest
from contextlib import redirect_stdout

from issue_agent.github_source import GitHubSource, main
from issue_agent.thread import MARKER, Kind

OWNER, REPO, BOT = "wlindley", "wlindley/forecast", "forecast-agent[bot]"
# How `gh ... list --json author` shows an App: `app/<slug>` plus is_bot.
GH_BOT = {"login": "app/forecast-agent", "is_bot": True}


def raw(number, body, author=None):
    """An issue/PR as `gh issue|pr list --json` returns it."""
    return {"number": number, "title": f"t{number}", "url": f"u{number}",
            "author": author or {"login": OWNER}, "body": body,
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


def source(agent_logins=frozenset(), **fake):
    return GitHubSource(REPO, OWNER, FakeGh(**fake), agent_logins=agent_logins)


class GitHubSourceTest(unittest.TestCase):
    def test_lists_only_open_issues_by_owner(self):
        fake = FakeGh()
        GitHubSource(REPO, OWNER, fake).pending()
        call = next(c for c in fake.calls if c[0] == "issue")
        self.assertEqual(call[call.index("--author") + 1], OWNER)
        self.assertEqual(call[call.index("--state") + 1], "open")

    def test_lists_open_prs_by_any_author_to_filter_by_trust(self):
        fake = FakeGh()
        GitHubSource(REPO, OWNER, fake).pending()
        call = next(c for c in fake.calls if c[0] == "pr")
        self.assertNotIn("--author", call)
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


class AgentLoginTest(unittest.TestCase):
    OWNER_ASKS = {f"repos/{REPO}/issues/4/comments": [rest("rename", 5)]}

    def test_marked_pr_opened_by_agent_bot_is_included(self):
        found = source({BOT}, prs=[raw(4, f"{MARKER} PR", GH_BOT)], api=self.OWNER_ASKS)
        self.assertEqual([t.number for t in found.pending()], [4])

    def test_bot_pr_is_ignored_without_agent_logins(self):
        found = source(prs=[raw(4, f"{MARKER} PR", GH_BOT)], api=self.OWNER_ASKS)
        self.assertEqual(found.pending(), [])

    def test_marked_pr_by_untrusted_user_is_ignored(self):
        found = source({BOT}, prs=[raw(4, f"{MARKER} PR", {"login": "eve"})],
                       api=self.OWNER_ASKS)
        self.assertEqual(found.pending(), [])

    def test_human_user_named_like_the_app_is_not_the_bot(self):
        found = source({BOT}, prs=[raw(4, f"{MARKER} PR", {"login": "forecast-agent"})],
                       api=self.OWNER_ASKS)
        self.assertEqual(found.pending(), [])

    def test_marked_bot_reply_last_is_not_pending(self):
        api = {f"repos/{REPO}/issues/2/comments": [rest(f"{MARKER} q?", 1, login=BOT)]}
        self.assertEqual(source({BOT}, issues=[raw(2, "add X")], api=api).pending(), [])


class MainTest(unittest.TestCase):
    def test_agent_login_flag_trusts_bot_replies_and_prints_json(self):
        api = {f"repos/{REPO}/issues/2/comments": [rest(f"{MARKER} q?", 1, login=BOT)]}
        fake = FakeGh(issues=[raw(2, "add X"), raw(3, "add Y")], api=api)
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--agent-login", BOT], run=fake)
        self.assertEqual(json.loads(out.getvalue()),
                         [{"kind": "issue", "number": 3, "title": "t3", "url": "u3"}])


if __name__ == "__main__":
    unittest.main()
