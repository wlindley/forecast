import unittest
from datetime import datetime, timezone

from issue_agent.thread import MARKER, Entry, Kind, Thread, Trust, pending

OWNER, BOT = "wlindley", "forecast-agent[bot]"
LEGACY = Trust(OWNER)
WITH_BOT = Trust(OWNER, frozenset({BOT}))


def entry(author, body, minute):
    return Entry(author, body, datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc))


def thread(*entries, number=1):
    return Thread(Kind.ISSUE, number, "t", "u", tuple(entries))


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
        # A str would make `in` a substring test, trusting e.g. "agent" inside BOT.
        with self.assertRaises(TypeError):
            Trust(OWNER, BOT)

    def test_agent_logins_accepts_any_iterable_of_logins(self):
        self.assertEqual(Trust(OWNER, [BOT]).agent_logins, frozenset({BOT}))


class PendingTest(unittest.TestCase):
    def test_returns_only_waiting_threads_lowest_number_first(self):
        done = thread(entry(OWNER, MARKER, 0), number=1)
        later = thread(entry(OWNER, "x", 0), number=5)
        earlier = thread(entry(OWNER, "y", 0), number=3)
        self.assertEqual(pending([later, done, earlier], LEGACY), [earlier, later])


if __name__ == "__main__":
    unittest.main()
