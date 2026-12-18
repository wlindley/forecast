import io
import json
import unittest
from contextlib import redirect_stdout
from typing import Any

from issue_agent.github_source import GitHubSource, main, make_gh_runner
from issue_agent.manual_step_policy import MANUAL_STEP_LABEL, MANUAL_STEP_MARKER, VERIFY_MARKER_PREFIX
from issue_agent.shepherd_policy import CheckStatus, ReviewState
from issue_agent.tests.fakes import FakeGh
from issue_agent.thread import MARKER, CodeLocation, Kind

OWNER, REPO, BOT = "wlindley", "wlindley/forecast", "forecast-agent[bot]"
GH_BOT = {"login": "app/forecast-agent", "is_bot": True}


def raw(number, body, author=None):
    return {"number": number, "title": f"t{number}", "url": f"u{number}",
            "author": author or {"login": OWNER}, "body": body,
            "createdAt": "2026-01-01T00:00:00Z"}


def rest(body, minute, login=OWNER, when="created_at", comment_id=None):
    item = {"user": {"login": login}, "body": body, when: f"2026-01-01T00:{minute:02d}:00Z"}
    if comment_id is not None:
        item["id"] = comment_id
    return item


def review(body, minute, login=OWNER):
    return rest(body, minute, login, when="submitted_at")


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


class PullRequestStatesTest(unittest.TestCase):
    def _pr_raw(self, number: int, head_oid: str = "a" * 40, **extra: object) -> dict[str, Any]:
        return {
            **raw(number, f"{MARKER} PR", GH_BOT),
            "headRefName": f"issue-{number}-fix",
            "headRefOid": head_oid,
            "baseRefName": "main",
            "isDraft": False,
            "isCrossRepository": False,
            "autoMergeRequest": None,
            **extra,
        }

    def test_parses_reviews_and_filters_check_runs_to_github_actions_latest(self) -> None:
        sha = "b" * 40
        api = {
            f"repos/{REPO}/pulls/4/reviews": [
                {"id": 10, "user": {"login": OWNER}, "state": "APPROVED", "body": "",
                 "submitted_at": "2026-01-01T00:05:00Z"},
            ],
        }
        objects: dict[str, dict[str, Any]] = {
            f"repos/{REPO}/commits/{sha}/check-runs": {
                "check_runs": [
                    {"id": 999, "name": "unit-tests", "app": {"id": 99999}, "status": "completed", "conclusion": "success"},
                    {"id": 100, "name": "unit-tests", "app": {"id": 15368}, "status": "completed", "conclusion": "failure"},
                    {"id": 101, "name": "unit-tests", "app": {"id": 15368}, "status": "completed", "conclusion": "success"},
                ],
            },
            f"repos/{REPO}/git/ref/heads/main": {"object": {"sha": "c" * 40}},
        }
        fake = FakeGh(prs=[self._pr_raw(4, sha, autoMergeRequest={"enabledAt": "2026-01-01T00:06:00Z"})],
                      api=api, objects=objects)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        [st] = src.pull_request_states()
        self.assertEqual(st.check_status, CheckStatus.PASSED)
        self.assertIsNone(st.failed_check_run_id)
        self.assertTrue(st.auto_merge_enabled)
        self.assertEqual(st.reviews[0].state, ReviewState.APPROVED)
        self.assertEqual(src.main_head_oid(), "c" * 40)

    def test_failed_and_pending_checks_and_skips_checks_when_unapproved(self) -> None:
        sha_fail, sha_unapproved = "1" * 40, "2" * 40
        api = {
            f"repos/{REPO}/pulls/5/reviews": [
                {"id": 11, "user": {"login": OWNER}, "state": "APPROVED", "body": "",
                 "submitted_at": "2026-01-01T00:05:00Z"},
            ],
            f"repos/{REPO}/pulls/6/reviews": [],
        }
        objects = {
            f"repos/{REPO}/commits/{sha_fail}/check-runs": {
                "check_runs": [
                    {"id": 202, "name": "unit-tests", "app": {"id": 15368}, "status": "completed", "conclusion": "failure"},
                ],
            },
        }
        fake = FakeGh(prs=[self._pr_raw(5, sha_fail), self._pr_raw(6, sha_unapproved)],
                      api=api, objects=objects)
        states = GitHubSource(REPO, OWNER, fake, agent_logins={BOT}).pull_request_states()
        self.assertEqual(states[0].check_status, CheckStatus.FAILED)
        self.assertEqual(states[0].failed_check_run_id, 202)
        self.assertEqual(states[1].check_status, CheckStatus.PENDING)
        self.assertFalse(any(sha_unapproved in " ".join(c) for c in fake.calls))

    def test_owner_opened_pr_admitted_to_shepherd_only_and_checks_only_when_approved(self) -> None:
        sha_unapproved, sha_approved, sha_untrusted = "3" * 40, "4" * 40, "5" * 40
        owner_unapproved = self._pr_raw(7, sha_unapproved, author={"login": OWNER}, body="Manual PR")
        owner_approved = self._pr_raw(8, sha_approved, author={"login": OWNER}, body="Manual PR 2")
        untrusted = self._pr_raw(9, sha_untrusted, author={"login": "mallory"}, body="Untrusted PR")
        api = {
            f"repos/{REPO}/issues/7/comments": [],
            f"repos/{REPO}/issues/8/comments": [rest("approved", 5, comment_id=801)],
            f"repos/{REPO}/issues/9/comments": [rest("approved", 5, comment_id=901)],
        }
        objects = {
            f"repos/{REPO}/commits/{sha_approved}/check-runs": {
                "check_runs": [
                    {"id": 303, "name": "unit-tests", "app": {"id": 15368}, "status": "completed", "conclusion": "success"},
                ],
            },
        }
        fake = FakeGh(prs=[owner_unapproved, owner_approved, untrusted], api=api, objects=objects)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        self.assertEqual([(t.number, t.mention_only) for t in src.pull_requests()], [(7, True), (8, True)])
        self.assertEqual(src.pending(), [])
        states = src.pull_request_states()
        self.assertEqual([s.thread.number for s in states], [7, 8])
        self.assertEqual(states[0].check_status, CheckStatus.PENDING)
        self.assertEqual(states[1].check_status, CheckStatus.PASSED)
        self.assertFalse(any(sha_unapproved in " ".join(c) for c in fake.calls))
        self.assertFalse(any("issues/9/comments" in " ".join(c) for c in fake.calls))
        self.assertFalse(any(sha_untrusted in " ".join(c) for c in fake.calls))

    def test_owner_pr_wakes_on_agent_mention_and_acknowledges_comment_only(self) -> None:
        owner_comment_pr = raw(10, "Manual PR", {"login": OWNER})
        owner_inline_pr = raw(11, "Manual PR 2", {"login": OWNER})
        untrusted_pr = raw(12, "Fork PR", {"login": "mallory"})
        api = {
            f"repos/{REPO}/issues/10/comments": [rest("@forecast-agent please check", 5, comment_id=901)],
            f"repos/{REPO}/pulls/11/comments": [rest("@forecast-agent simplify", 6, comment_id=902)],
            f"repos/{REPO}/issues/12/comments": [rest("@forecast-agent hi", 7, comment_id=903)],
        }
        fake = FakeGh(prs=[owner_comment_pr, owner_inline_pr, untrusted_pr], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        found = src.pending()
        self.assertEqual([(t.kind, t.number, t.mention_only) for t in found], [
            (Kind.PULL_REQUEST, 10, True),
            (Kind.PULL_REQUEST, 11, True),
        ])
        for item in found:
            src.acknowledge(item)
        posts = [c for c in fake.calls if "--method" in c]
        self.assertEqual(posts, [
            ["api", "--method", "POST", f"repos/{REPO}/issues/comments/901/reactions", "-f", "content=eyes"],
            ["api", "--method", "POST", f"repos/{REPO}/pulls/comments/902/reactions", "-f", "content=eyes"],
        ])
        self.assertFalse(any("issues/12/comments" in " ".join(c) for c in fake.calls))


class ManualStepSourceTest(unittest.TestCase):
    def test_lists_open_manual_step_label_alongside_owner_and_deduplicates(self) -> None:
        overlap = raw(10, "run cmd") | {"labels": [{"name": MANUAL_STEP_LABEL}]}
        normal = raw(12, "build feature") | {"labels": [{"name": "enhancement"}]}
        fake = FakeGh(issues=[overlap, normal], manual_step_issues=[overlap])
        threads = GitHubSource(REPO, OWNER, fake, agent_logins={BOT}).issues()
        issue_calls = [c for c in fake.calls if c[0] == "issue"]
        self.assertEqual(len(issue_calls), 2)
        self.assertEqual(issue_calls[0][issue_calls[0].index("--author") + 1], OWNER)
        self.assertEqual(issue_calls[1][issue_calls[1].index("--label") + 1], MANUAL_STEP_LABEL)
        self.assertEqual(issue_calls[1][issue_calls[1].index("--state") + 1], "open")
        self.assertEqual([(t.number, t.manual_step) for t in threads], [(10, True), (12, False)])
        comment_calls = [c for c in fake.calls if "issues/10/comments" in " ".join(c)]
        self.assertEqual(len(comment_calls), 1)

    def test_open_bot_manual_step_is_silent_until_owner_comments_and_acks_comment_only(self) -> None:
        silent_bot = raw(10, f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", GH_BOT) | {
            "labels": [{"name": MANUAL_STEP_LABEL}],
        }
        asked_bot = raw(11, f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", GH_BOT) | {
            "labels": [{"name": MANUAL_STEP_LABEL}],
        }
        api = {
            f"repos/{REPO}/issues/10/comments": [],
            f"repos/{REPO}/issues/11/comments": [rest("step 2 failed", 2, comment_id=501)],
        }
        fake = FakeGh(manual_step_issues=[silent_bot, asked_bot], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        found = src.pending()
        self.assertEqual([(t.number, t.manual_step) for t in found], [(11, True)])
        src.acknowledge(found[0])
        posts = [c for c in fake.calls if "--method" in c]
        self.assertEqual(posts, [
            ["api", "--method", "POST", f"repos/{REPO}/issues/comments/501/reactions", "-f", "content=eyes"],
        ])

    def test_open_untrusted_manual_step_issue_is_ignored_without_fetching_comments(self) -> None:
        spoof = raw(13, f"{MANUAL_STEP_MARKER}\nspoof", {"login": "mallory"}) | {
            "labels": [{"name": MANUAL_STEP_LABEL}],
        }
        unmarked_bot = raw(14, f"{MANUAL_STEP_MARKER}\nno marker", GH_BOT) | {
            "labels": [{"name": MANUAL_STEP_LABEL}],
        }
        api = {
            f"repos/{REPO}/issues/13/comments": [rest("help?", 2, comment_id=601)],
            f"repos/{REPO}/issues/14/comments": [rest("help?", 2, comment_id=602)],
        }
        fake = FakeGh(manual_step_issues=[spoof, unmarked_bot], api=api)
        found = GitHubSource(REPO, OWNER, fake, agent_logins={BOT}).pending()
        self.assertEqual(found, [])
        self.assertFalse(any("issues/13/comments" in " ".join(c) for c in fake.calls))
        self.assertFalse(any("issues/14/comments" in " ".join(c) for c in fake.calls))

    def test_open_owner_manual_step_by_label_or_marker_wakes_only_on_owner_comment(self) -> None:
        by_label_silent = raw(15, "run cmd") | {"labels": [{"name": MANUAL_STEP_LABEL}]}
        by_marker_silent = raw(16, f"{MANUAL_STEP_MARKER}\nrun cmd") | {"labels": []}
        by_label_asked = raw(17, "run cmd") | {"labels": [{"name": MANUAL_STEP_LABEL}]}
        api = {f"repos/{REPO}/issues/17/comments": [rest("which flag?", 3, comment_id=701)]}
        fake = FakeGh(issues=[by_label_silent, by_marker_silent, by_label_asked], api=api)
        src = GitHubSource(REPO, OWNER, fake, agent_logins={BOT})
        found = src.pending()
        self.assertEqual([(t.number, t.manual_step) for t in found], [(17, True)])
        src.acknowledge(found[0])
        posts = [c for c in fake.calls if "--method" in c]
        self.assertEqual(posts, [
            ["api", "--method", "POST", f"repos/{REPO}/issues/comments/701/reactions", "-f", "content=eyes"],
        ])

    def test_closed_manual_step_issues_filters_and_fetches_closed_by_only_for_unverified(self) -> None:
        base = {"labels": [{"name": MANUAL_STEP_LABEL}], "closedAt": "2026-01-01T00:10:00Z", "stateReason": "COMPLETED"}
        eligible = raw(20, f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", GH_BOT) | base
        not_planned = raw(21, f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", GH_BOT) | base | {"stateReason": "NOT_PLANNED"}
        already_verified = raw(22, f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", GH_BOT) | base
        untrusted = raw(23, f"{MANUAL_STEP_MARKER}\nspoof", {"login": "mallory"}) | base
        api = {
            f"repos/{REPO}/issues/20/comments": [],
            f"repos/{REPO}/issues/22/comments": [
                rest(f"{MARKER}\n{VERIFY_MARKER_PREFIX} closed_at=2026-01-01T00:10:00Z verdict=passed -->", 11, login=BOT),
            ],
        }
        objects = {f"repos/{REPO}/issues/20": {"closed_by": {"login": OWNER}}}
        fake = FakeGh(closed_issues=[eligible, not_planned, already_verified, untrusted], api=api, objects=objects)
        found = GitHubSource(REPO, OWNER, fake, agent_logins={BOT}).closed_manual_step_issues()
        self.assertEqual([i.thread.number for i in found], [20])
        self.assertTrue(found[0].thread.manual_step)
        self.assertEqual(found[0].closed_by, OWNER)
        self.assertFalse(any(c == ["api", f"repos/{REPO}/issues/21"] for c in fake.calls))
        self.assertFalse(any(c == ["api", f"repos/{REPO}/issues/22"] for c in fake.calls))
        self.assertFalse(any(c == ["api", f"repos/{REPO}/issues/23"] for c in fake.calls))


if __name__ == "__main__":
    unittest.main()
