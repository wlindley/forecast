import io
import json
import unittest
from contextlib import redirect_stdout

from issue_agent.github_source import GitHubSource, main, make_gh_runner
from issue_agent.thread import MARKER, CodeLocation, Kind

OWNER, REPO, BOT = "wlindley", "wlindley/forecast", "forecast-agent[bot]"
# How `gh ... list --json author` shows an App: `app/<slug>` plus is_bot.
GH_BOT = {"login": "app/forecast-agent", "is_bot": True}


def raw(number, body, author=None):
    """An issue/PR as `gh issue|pr list --json` returns it."""
    return {"number": number, "title": f"t{number}", "url": f"u{number}",
            "author": author or {"login": OWNER}, "body": body,
            "createdAt": "2026-01-01T00:00:00Z"}


def rest(body, minute, login=OWNER, when="created_at", comment_id=None):
    """A comment/review as the REST API returns it."""
    item = {"user": {"login": login}, "body": body, when: f"2026-01-01T00:{minute:02d}:00Z"}
    if comment_id is not None:
        item["id"] = comment_id
    return item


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
            if "--method" in args:
                return "{}"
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

    def test_pr_inline_review_comments_capture_file_line_range_and_outdated(self):
        single = rest("rename", 1, comment_id=10) | {"path": "src/a.py", "line": 42}
        multi = rest("extract", 2, comment_id=11) | {"path": "src/b.py", "start_line": 10, "line": 14}
        outdated = rest("old", 3, comment_id=12) | {
            "path": "src/c.py", "line": None, "original_start_line": 5, "original_line": 8,
        }
        file_only = rest("whole file", 4, comment_id=13) | {"path": "README.md", "line": None}
        bad_range = rest("bad start", 5, comment_id=14) | {"path": "src/d.py", "start_line": 99, "line": 10}
        api = {f"repos/{REPO}/pulls/4/comments": [single, multi, outdated, file_only, bad_range]}
        [t] = source({BOT}, prs=[raw(4, f"{MARKER} PR", GH_BOT)], api=api).pending()
        locs = [e.location for e in t.entries[1:]]
        self.assertEqual(locs, [
            CodeLocation("src/a.py", 42),
            CodeLocation("src/b.py", 14, 10),
            CodeLocation("src/c.py", 8, 5, outdated=True),
            CodeLocation("README.md"),
            CodeLocation("src/d.py", 10),
        ])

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


class AcknowledgeTest(unittest.TestCase):
    def _post_calls(self, fake):
        return [c for c in fake.calls if "--method" in c]

    def test_new_issue_gets_eyes_on_issue(self):
        fake = FakeGh(issues=[raw(2, "add X")])
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        [t] = src.pending()
        src.acknowledge(t)
        self.assertEqual(self._post_calls(fake), [
            ["api", "--method", "POST", f"repos/{REPO}/issues/2/reactions", "-f", "content=eyes"],
        ])

    def test_unanswered_issue_comments_get_eyes_and_untrusted_are_skipped(self):
        api = {f"repos/{REPO}/issues/2/comments": [
            rest(f"{MARKER} q?", 1, login=BOT, comment_id=100),
            rest("first", 2, comment_id=101),
            rest("intruder", 3, login="eve", comment_id=999),
            rest("second", 4, comment_id=102),
        ]}
        fake = FakeGh(issues=[raw(2, "add X")], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        [t] = src.pending()
        src.acknowledge(t)
        self.assertEqual(self._post_calls(fake), [
            ["api", "--method", "POST", f"repos/{REPO}/issues/comments/101/reactions", "-f", "content=eyes"],
            ["api", "--method", "POST", f"repos/{REPO}/issues/comments/102/reactions", "-f", "content=eyes"],
        ])

    def test_pr_inline_review_comment_gets_eyes_on_pulls_endpoint(self):
        api = {f"repos/{REPO}/pulls/4/comments": [rest("nit", 5, comment_id=202)]}
        fake = FakeGh(prs=[raw(4, f"{MARKER} PR", GH_BOT)], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        [t] = src.pending()
        src.acknowledge(t)
        self.assertEqual(self._post_calls(fake), [
            ["api", "--method", "POST", f"repos/{REPO}/pulls/comments/202/reactions", "-f", "content=eyes"],
        ])

    def test_pr_review_and_idless_comment_and_answered_thread_make_no_post(self):
        api = {
            f"repos/{REPO}/pulls/4/reviews": [review("looks good", 5)],
            f"repos/{REPO}/issues/5/comments": [rest("no id", 2)],
            f"repos/{REPO}/issues/6/comments": [rest(f"{MARKER} done", 1, login=BOT, comment_id=300)],
        }
        fake = FakeGh(issues=[raw(5, f"{MARKER} old"), raw(6, "done")],
                      prs=[raw(4, f"{MARKER} PR", GH_BOT)], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        for t in [*src.issues(), *src.pull_requests()]:
            src.acknowledge(t)
        self.assertEqual(self._post_calls(fake), [])


class MainTest(unittest.TestCase):
    def test_agent_login_flag_trusts_bot_replies_and_prints_json(self):
        api = {f"repos/{REPO}/issues/2/comments": [rest(f"{MARKER} q?", 1, login=BOT)]}
        fake = FakeGh(issues=[raw(2, "add X"), raw(3, "add Y")], api=api)
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--agent-login", BOT], run=fake)
        self.assertEqual(json.loads(out.getvalue()),
                         [{"kind": "issue", "number": 3, "title": "t3", "url": "u3"}])


class MakeGhRunnerTest(unittest.TestCase):
    def test_passes_fresh_env_on_each_call(self):
        seen = []
        tokens = iter(["t1", "t2"])

        def fake_gh(args, *, env=None):
            seen.append((args, env))
            return "[]"

        runner = make_gh_runner(lambda: {"GH_TOKEN": next(tokens)}, run=fake_gh)
        runner(["issue", "list"])
        runner(["pr", "list"])
        self.assertEqual([e["GH_TOKEN"] for _, e in seen], ["t1", "t2"])


if __name__ == "__main__":
    unittest.main()
