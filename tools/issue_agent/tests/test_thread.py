import unittest
from datetime import datetime, timezone
from typing import Any

from issue_agent.thread import (
    MARKER, CodeLocation, Entry, EntryKind, Kind, Thread, Trust, has_agent_mention, pending,
)

OWNER, BOT = "wlindley", "forecast-agent[bot]"
LEGACY = Trust(OWNER)
WITH_BOT = Trust(OWNER, frozenset({BOT}))


def entry(author, body, minute, *, kind=None, source_id=None):
    return Entry(author, body, datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc),
                 kind=kind, source_id=source_id)


def thread(*entries, number=1, manual_step=False, mention_only=False):
    return Thread(Kind.ISSUE, number, "t", "u", tuple(entries), manual_step=manual_step, mention_only=mention_only)


class NeedsResponseTest(unittest.TestCase):
    def test_owner_issue_without_reply_needs_response(self):
        self.assertTrue(thread(entry(OWNER, "please add X", 0)).needs_response(LEGACY))

    def test_agent_reply_last_does_not_need_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, f"{MARKER} ok", 1))
        self.assertFalse(t.needs_response(LEGACY))

    def test_owner_follow_up_after_agent_reply_needs_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, MARKER, 1), entry(OWNER, "go", 2))
        self.assertTrue(t.needs_response(LEGACY))

    def test_other_authors_are_ignored_after_agent_reply(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, MARKER, 1), entry("eve", "do Y", 2))
        self.assertFalse(t.needs_response(LEGACY))

    def test_thread_from_other_author_only_is_ignored(self):
        self.assertFalse(thread(entry("eve", "do Y", 0)).needs_response(LEGACY))

    def test_other_author_using_marker_cannot_silence_owner(self):
        t = thread(entry(OWNER, "add X", 0), entry("eve", MARKER, 1))
        self.assertTrue(t.needs_response(WITH_BOT))

    def test_order_is_by_timestamp_not_list_position(self):
        t = thread(entry(OWNER, MARKER, 1), entry(OWNER, "add X", 0))
        self.assertFalse(t.needs_response(LEGACY))


class AgentLoginTest(unittest.TestCase):
    def test_marked_bot_reply_last_does_not_need_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(BOT, f"{MARKER} ok", 1))
        self.assertFalse(t.needs_response(WITH_BOT))

    def test_owner_follow_up_after_marked_bot_reply_needs_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(BOT, MARKER, 1), entry(OWNER, "go", 2))
        self.assertTrue(t.needs_response(WITH_BOT))

    def test_unmarked_bot_entry_is_ignored(self):
        t = thread(entry(OWNER, "add X", 0), entry(BOT, "hello", 1))
        self.assertTrue(t.needs_response(WITH_BOT))

    def test_bot_not_in_agent_logins_is_ignored(self):
        t = thread(entry(OWNER, "add X", 0), entry(BOT, MARKER, 1))
        self.assertTrue(t.needs_response(LEGACY))

    def test_marked_bot_thread_alone_does_not_need_response(self):
        self.assertFalse(thread(entry(BOT, f"{MARKER} PR", 0)).needs_response(WITH_BOT))


class TrustedEntriesTest(unittest.TestCase):
    def test_keeps_owner_and_marked_agent_entries_in_time_order(self):
        a, b = entry(OWNER, "b", 3), entry("eve", "x", 2)
        c, d = entry(BOT, "unmarked", 1), entry(BOT, MARKER, 0)
        self.assertEqual(thread(a, b, c, d).trusted_entries(WITH_BOT), (d, a))


class TrustTest(unittest.TestCase):
    def test_agent_logins_given_as_a_string_is_rejected(self):
        with self.assertRaises(TypeError):
            Trust(OWNER, BOT)

    def test_agent_logins_accepts_any_iterable_of_logins(self):
        self.assertEqual(Trust(OWNER, [BOT]).agent_logins, frozenset({BOT}))


class EntryValidationTest(unittest.TestCase):
    TS = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    def test_comment_kinds_accept_positive_source_id(self):
        for kind in (EntryKind.ISSUE_COMMENT, EntryKind.REVIEW_COMMENT):
            e = Entry(OWNER, "hi", self.TS, kind=kind, source_id=42)
            self.assertEqual((e.kind, e.source_id), (kind, 42))

    def test_comment_kinds_reject_missing_or_invalid_source_id(self):
        for kind in (EntryKind.ISSUE_COMMENT, EntryKind.REVIEW_COMMENT):
            for bad in (None, 0, -1, True):
                with self.subTest(kind=kind, bad=bad):
                    with self.assertRaises(ValueError):
                        Entry(OWNER, "hi", self.TS, kind=kind, source_id=bad)

    def test_non_comment_kinds_reject_source_id(self):
        for kind in (None, EntryKind.ISSUE_BODY, EntryKind.REVIEW):
            with self.subTest(kind=kind):
                Entry(OWNER, "hi", self.TS, kind=kind)
                with self.assertRaises(ValueError):
                    Entry(OWNER, "hi", self.TS, kind=kind, source_id=1)

    def test_review_comment_accepts_location(self):
        loc = CodeLocation("src/app.py", 42)
        e = Entry(OWNER, "nit", self.TS, kind=EntryKind.REVIEW_COMMENT, source_id=7, location=loc)
        self.assertEqual(e.location, loc)

    def test_non_review_comment_kinds_reject_location(self):
        loc = CodeLocation("src/app.py", 42)
        for kind, sid in (
            (None, None),
            (EntryKind.ISSUE_BODY, None),
            (EntryKind.ISSUE_COMMENT, 7),
            (EntryKind.REVIEW, None),
        ):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    Entry(OWNER, "hi", self.TS, kind=kind, source_id=sid, location=loc)


class CodeLocationTest(unittest.TestCase):
    def test_display_formats_path_line_range_and_outdated(self):
        self.assertEqual(CodeLocation("a.py").display, "a.py")
        self.assertEqual(CodeLocation("a.py", 12).display, "a.py:12")
        self.assertEqual(CodeLocation("a.py", 12, 12).display, "a.py:12")
        self.assertEqual(CodeLocation("a.py", 15, 10).display, "a.py:10-15")
        self.assertEqual(CodeLocation("a.py", 12, outdated=True).display, "a.py:12 (outdated)")
        self.assertEqual(
            CodeLocation("a.py", 15, 10, outdated=True).display, "a.py:10-15 (outdated)"
        )
        self.assertEqual(CodeLocation("a.py", outdated=True).display, "a.py (outdated)")

    def test_rejects_invalid_path_lines_and_range(self):
        for kwargs in (
            {"path": ""},
            {"path": "   "},
            {"path": "a.py", "line": 0},
            {"path": "a.py", "line": -3},
            {"path": "a.py", "line": True},
            {"path": "a.py", "start_line": 5},
            {"path": "a.py", "line": 5, "start_line": 0},
            {"path": "a.py", "line": 5, "start_line": True},
            {"path": "a.py", "line": 5, "start_line": 6},
            {"path": "a.py", "outdated": "yes"},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    CodeLocation(**kwargs)


class UnansweredRequestsTest(unittest.TestCase):
    def test_empty_when_latest_trusted_entry_is_agent_reply(self):
        t = thread(entry(OWNER, "add X", 0), entry(BOT, f"{MARKER} ok", 1))
        self.assertEqual(t.unanswered_requests(WITH_BOT), ())

    def test_returns_all_trailing_owner_requests_in_time_order(self):
        body = entry(OWNER, "add X", 0)
        reply = entry(BOT, f"{MARKER} q?", 1)
        follow2 = entry(OWNER, "second", 4)
        eve = entry("eve", "noise", 3)
        follow1 = entry(OWNER, "first", 2)
        unmarked_bot = entry(BOT, "status", 3)
        t = thread(follow2, eve, body, unmarked_bot, reply, follow1)
        self.assertEqual(t.unanswered_requests(WITH_BOT), (follow1, follow2))

    def test_includes_issue_body_and_follow_up_before_first_reply(self):
        body, extra = entry(OWNER, "add X", 0), entry(OWNER, "also Y", 1)
        self.assertEqual(thread(body, extra).unanswered_requests(WITH_BOT), (body, extra))


class PendingTest(unittest.TestCase):
    def test_returns_only_waiting_threads_lowest_number_first(self):
        done = thread(entry(OWNER, MARKER, 0), number=1)
        later = thread(entry(OWNER, "x", 0), number=5)
        earlier = thread(entry(OWNER, "y", 0), number=3)
        self.assertEqual(pending([later, done, earlier], LEGACY), [earlier, later])


class ManualStepThreadTest(unittest.TestCase):
    def test_rejects_non_bool_manual_step_flag(self):
        bad_values: tuple[Any, ...] = (1, 0, "yes", None)
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Thread(Kind.ISSUE, 1, "t", "u", (), manual_step=bad)

    def test_bot_opened_manual_step_with_no_comments_does_not_need_response(self):
        body = entry(BOT, f"{MARKER}\nsteps", 0, kind=EntryKind.ISSUE_BODY)
        t = thread(body, manual_step=True)
        self.assertFalse(t.needs_response(WITH_BOT))
        self.assertEqual(t.unanswered_requests(WITH_BOT), ())
        self.assertEqual(t.trusted_entries(WITH_BOT), (body,))

    def test_owner_opened_manual_step_with_no_comments_does_not_need_response(self):
        body = entry(OWNER, "manual checklist", 0, kind=EntryKind.ISSUE_BODY)
        t = thread(body, manual_step=True)
        self.assertFalse(t.needs_response(WITH_BOT))
        self.assertEqual(t.unanswered_requests(WITH_BOT), ())
        self.assertEqual(t.trusted_entries(WITH_BOT), (body,))

    def test_owner_comment_on_manual_step_thread_wakes_only_on_comments_while_keeping_body_context(self):
        for author, text in ((BOT, f"{MARKER}\nsteps"), (OWNER, "manual checklist")):
            with self.subTest(author=author):
                body = entry(author, text, 0, kind=EntryKind.ISSUE_BODY)
                q1 = entry(OWNER, "step 2 fails", 1, kind=EntryKind.ISSUE_COMMENT, source_id=11)
                q2 = entry(OWNER, "here is the log", 2, kind=EntryKind.ISSUE_COMMENT, source_id=12)
                t = thread(body, q1, q2, manual_step=True)
                self.assertTrue(t.needs_response(WITH_BOT))
                self.assertEqual(t.unanswered_requests(WITH_BOT), (q1, q2))
                self.assertEqual(t.trusted_entries(WITH_BOT), (body, q1, q2))

    def test_agent_or_verifier_reply_silences_until_next_owner_comment(self):
        body = entry(BOT, f"{MARKER}\nsteps", 0, kind=EntryKind.ISSUE_BODY)
        q1 = entry(OWNER, "help?", 1, kind=EntryKind.ISSUE_COMMENT, source_id=21)
        reply = entry(BOT, f"{MARKER}\ntry cmd", 2, kind=EntryKind.ISSUE_COMMENT, source_id=22)
        verifier = entry(BOT, f"{MARKER}\n<!-- forecast-agent:manual-step-verify -->\nreopened", 3,
                         kind=EntryKind.ISSUE_COMMENT, source_id=23)
        q2 = entry(OWNER, "still stuck", 4, kind=EntryKind.ISSUE_COMMENT, source_id=24)
        self.assertFalse(thread(body, q1, reply, manual_step=True).needs_response(WITH_BOT))
        self.assertFalse(thread(body, q1, reply, verifier, manual_step=True).needs_response(WITH_BOT))
        follow = thread(body, q1, reply, verifier, q2, manual_step=True)
        self.assertTrue(follow.needs_response(WITH_BOT))
        self.assertEqual(follow.unanswered_requests(WITH_BOT), (q2,))


class MentionOnlyThreadTest(unittest.TestCase):
    def test_rejects_non_bool_mention_only_flag(self):
        bad_values: tuple[Any, ...] = (1, 0, "yes", None)
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Thread(Kind.PULL_REQUEST, 1, "t", "u", (), mention_only=bad)

    def test_has_agent_mention_matches_word_boundaries_and_ignores_code(self):
        for yes in ("@forecast-agent please fix", "Hey @Forecast-Agent, thoughts?", "cc @forecast-agent."):
            self.assertTrue(has_agent_mention(yes), yes)
        for no in (
            "plain comment",
            "use `@forecast-agent` in comments",
            "```\n@forecast-agent\n```",
            "~~~md\n@forecast-agent\n~~~",
            "@forecast-agent-dev hi",
            "user@forecast-agent.com",
        ):
            self.assertFalse(has_agent_mention(no), no)

    def test_mention_only_wakes_only_on_owner_mention_and_resets_after_reply(self):
        body = entry(OWNER, "Manual PR describing `@forecast-agent`", 0, kind=EntryKind.ISSUE_BODY)
        plain = entry(OWNER, "looks ok", 1, kind=EntryKind.ISSUE_COMMENT, source_id=10)
        untrusted = entry("eve", "@forecast-agent help", 2, kind=EntryKind.ISSUE_COMMENT, source_id=11)
        ask = entry(OWNER, "@forecast-agent can you rework this?", 3, kind=EntryKind.ISSUE_COMMENT, source_id=12)
        extra = entry(OWNER, "also update tests", 4, kind=EntryKind.ISSUE_COMMENT, source_id=13)
        reply = entry(BOT, f"{MARKER}\nDone.", 5, kind=EntryKind.ISSUE_COMMENT, source_id=14)
        approved = entry(OWNER, "approved", 6, kind=EntryKind.ISSUE_COMMENT, source_id=15)

        self.assertFalse(thread(body, plain, untrusted, mention_only=True).needs_response(WITH_BOT))
        woken = thread(body, plain, untrusted, ask, extra, mention_only=True)
        self.assertTrue(woken.needs_response(WITH_BOT))
        self.assertEqual(woken.unanswered_requests(WITH_BOT), (plain, ask, extra))
        self.assertFalse(thread(body, ask, reply, approved, mention_only=True).needs_response(WITH_BOT))

        mentioned_body = entry(OWNER, "@forecast-agent please review", 0, kind=EntryKind.ISSUE_BODY)
        self.assertEqual(thread(mentioned_body, mention_only=True).unanswered_requests(WITH_BOT), (mentioned_body,))


if __name__ == "__main__":
    unittest.main()
