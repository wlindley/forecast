"""Boundary tests for `forecast_common.validation`."""
from __future__ import annotations

import math
import unittest

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
    require_pos_int,
    require_timezone,
    validate_path_id,
    validate_sha256_hex,
)


class ValidationTest(unittest.TestCase):
    def test_require_non_empty_str_handles_trimmed_flag_and_rejects_blank(self) -> None:
        self.assertEqual(require_non_empty_str("hello", "title"), "hello")
        self.assertEqual(require_non_empty_str(" hi ", "title"), " hi ")
        self.assertEqual(require_non_empty_str("hi", "title", trimmed=True), "hi")
        for bad in ("", "   ", "\t\n", None, 42):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "title"):
                    require_non_empty_str(bad, "title")
        with self.assertRaisesRegex(ValueError, "key"):
            require_non_empty_str(" padded ", "key", trimmed=True)

    def test_int_and_float_validators_reject_bools_and_out_of_range(self) -> None:
        self.assertEqual(require_non_neg_int(0, "n"), 0)
        self.assertEqual(require_non_neg_int(5, "n"), 5)
        for bad in (-1, True, False, 1.5, "1"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "n"):
                    require_non_neg_int(bad, "n")

        self.assertEqual(require_pos_int(1, "pos"), 1)
        for bad in (0, -3, True, False, 2.0, "2"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "pos"):
                    require_pos_int(bad, "pos")

        self.assertEqual(require_finite_float(3, "val"), 3.0)
        self.assertEqual(require_finite_float(-1.25, "val"), -1.25)
        for bad_float in (math.nan, math.inf, -math.inf, True, False, "1.0", None):
            with self.subTest(bad=bad_float):
                with self.assertRaisesRegex(ValueError, "val"):
                    require_finite_float(bad_float, "val")

    def test_require_timezone_validates_iana_names(self) -> None:
        self.assertEqual(require_timezone("UTC"), "UTC")
        self.assertEqual(require_timezone("Pacific/Auckland"), "Pacific/Auckland")
        for bad in ("", " UTC ", "Mars/Olympus_Mons", 123):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "tz"):
                    require_timezone(bad, "tz")

    def test_validate_sha256_hex_enforces_64_lowercase_hex(self) -> None:
        digest = "a" * 64
        self.assertEqual(validate_sha256_hex(digest, "digest"), digest)
        for bad in ("a" * 63, "a" * 65, "A" * 64, "g" * 64, "", 0):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "digest"):
                    validate_sha256_hex(bad, "digest")

    def test_validate_path_id_blocks_traversal_and_enforces_max_len(self) -> None:
        self.assertEqual(validate_path_id("model_v1.2-rc1", "artifact_id"), "model_v1.2-rc1")
        self.assertEqual(validate_path_id("a" * 128, "artifact_id", max_len=128), "a" * 128)
        for bad in ("", ".hidden", "a..b", "a/b", "a\\b", "-dash", "bad space", "a" * 64, 99):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "artifact_id"):
                    validate_path_id(bad, "artifact_id")
        with self.assertRaises(ValueError):
            validate_path_id("ok", "artifact_id", max_len=0)


if __name__ == "__main__":
    unittest.main()
