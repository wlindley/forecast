import unittest
from datetime import datetime, timezone

from issue_agent.thread import MARKER, Entry, Kind, Thread, pending

OWNER = "wlindley"


def entry(author, body, minute):
    return Entry(author, body, datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc))


def thread(*entries, number=1):
    return Thread(Kind.ISSUE, number, "t", "u", tuple(entries))


class NeedsResponseTest(unittest.TestCase):
    def test_owner_issue_without_reply_needs_response(self):
        self.assertTrue(thread(entry(OWNER, "please add X", 0)).needs_response(OWNER))

    def test_agent_reply_last_does_not_need_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, f"{MARKER} ok", 1))
        self.assertFalse(t.needs_response(OWNER))

    def test_owner_follow_up_after_agent_reply_needs_response(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, MARKER, 1), entry(OWNER, "go", 2))
        self.assertTrue(t.needs_response(OWNER))

    def test_other_authors_are_ignored_after_agent_reply(self):
        t = thread(entry(OWNER, "add X", 0), entry(OWNER, MARKER, 1), entry("eve", "do Y", 2))
        self.assertFalse(t.needs_response(OWNER))

    def test_thread_from_other_author_only_is_ignored(self):
        self.assertFalse(thread(entry("eve", "do Y", 0)).needs_response(OWNER))

    def test_other_author_using_marker_cannot_silence_owner(self):
        t = thread(entry(OWNER, "add X", 0), entry("eve", MARKER, 1))
        self.assertTrue(t.needs_response(OWNER))

    def test_order_is_by_timestamp_not_list_position(self):
        t = thread(entry(OWNER, MARKER, 1), entry(OWNER, "add X", 0))
        self.assertFalse(t.needs_response(OWNER))

    def test_entries_by_filters_and_sorts(self):
        a, b, c = entry(OWNER, "b", 2), entry("eve", "x", 1), entry(OWNER, "a", 0)
        self.assertEqual(thread(a, b, c).entries_by(OWNER), (c, a))


class PendingTest(unittest.TestCase):
    def test_returns_only_waiting_threads_lowest_number_first(self):
        done = thread(entry(OWNER, MARKER, 0), number=1)
        later = thread(entry(OWNER, "x", 0), number=5)
        earlier = thread(entry(OWNER, "y", 0), number=3)
        self.assertEqual(pending([later, done, earlier], OWNER), [earlier, later])


if __name__ == "__main__":
    unittest.main()
