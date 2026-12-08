"""Boundary tests for `quality.schema` models, validation, and JSON codecs.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Verifies frozen dataclass validation, camelCase round-trips, derived
    properties, and line-independent `Violation.key` generation.
"""
from __future__ import annotations

import unittest

from quality.schema import DEFAULT_MAX_FUNCTION_SLOC, SCHEMA_VERSION, Violation, ViolationKind


class CoreSchemaTest(unittest.TestCase):
    def test_violation_key_excludes_line_and_roundtrips(self) -> None:
        v1 = Violation(ViolationKind.DEEP_IMPORT, "a/b.py", "pkg.internal", 12, "deep")
        v2 = Violation(ViolationKind.DEEP_IMPORT, "a/b.py", "pkg.internal", 99, "deep")
        self.assertEqual(v1.key, "deep_import:a/b.py:pkg.internal")
        self.assertEqual(v1.key, v2.key)
        self.assertEqual(Violation.from_dict(v1.to_dict()), v1)

    def test_violation_rejects_invalid_fields(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(DEFAULT_MAX_FUNCTION_SLOC, 30)
        for bad_args in (
            (ViolationKind.IMPORT_CYCLE, "", "sym", 1, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", " ", 1, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", "sym", 0, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", "sym", 1, ""),
        ):
            with self.assertRaises(ValueError):
                Violation(*bad_args)
        with self.assertRaises(ValueError):
            Violation.from_dict({"kind": "bogus", "path": "a.py", "symbol": "s", "line": 1, "detail": "d"})


if __name__ == "__main__":
    unittest.main()
