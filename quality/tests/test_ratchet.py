from __future__ import annotations

import unittest

from quality.contract import AllowlistContract, AllowlistEntry
from quality.ratchet import evaluate_ratchet
from quality.schema import Violation, ViolationKind


class RatchetTest(unittest.TestCase):
    def test_ratchet_passes_on_exact_allowlist_and_fails_on_new_or_stale(self) -> None:
        v1 = Violation(ViolationKind.DEEP_IMPORT, "a.py", "b.c", 10, "deep")
        v2 = Violation(ViolationKind.FUNCTION_TOO_LONG, "a.py", "big", 20, "long")
        allow_v1 = AllowlistContract((AllowlistEntry(v1.key, "legacy"),))

        exact = evaluate_ratchet((v1,), allow_v1)
        self.assertTrue(exact.passed)
        self.assertEqual(exact.allowlisted_violations, (v1,))

        with_new = evaluate_ratchet((v1, v2), allow_v1)
        self.assertFalse(with_new.passed)
        self.assertEqual(with_new.new_violations, (v2,))
        self.assertEqual(with_new.stale_allowlist_entries, ())

        with_stale = evaluate_ratchet((), allow_v1)
        self.assertFalse(with_stale.passed)
        self.assertEqual(with_stale.stale_allowlist_entries, (v1.key,))


if __name__ == "__main__":
    unittest.main()
