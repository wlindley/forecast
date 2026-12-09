"""Boundary tests for `mutation_testing.models`."""
from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

from mutation_testing.models import (
    MAX_SURVIVORS_PER_MODULE,
    ModuleMutationRecord,
    MutationCacheKey,
    SurvivingMutant,
    compute_mutation_score,
    validate_git_sha,
)

_SHA_A = "a" * 40
_HEX_1 = "1" * 64
_HEX_2 = "2" * 64
_TS = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)


class ModelsTest(unittest.TestCase):
    def test_compute_mutation_score_counts_killed_and_timeout_and_handles_zero(self) -> None:
        self.assertIsNone(compute_mutation_score(0, 0, 0))
        self.assertEqual(compute_mutation_score(8, 2, 0), 80.0)
        self.assertEqual(compute_mutation_score(7, 2, 1), 80.0)
        self.assertEqual(compute_mutation_score(1, 2, 0), 33.3)
        with self.assertRaises(ValueError):
            compute_mutation_score(-1, 0, 0)

    def test_record_properties_and_json_roundtrip(self) -> None:
        survivor = SurvivingMutant(line=42, operator="core/ReplaceGtWithGtE", summary="- a > b | + a >= b")
        rec = ModuleMutationRecord(
            path="status_page/git_metrics.py",
            package="status_page",
            evaluated_sha=_SHA_A,
            evaluated_at=_TS,
            module_sha256=_HEX_1,
            test_suite_sha256=_HEX_2,
            tool_version="cosmic-ray:8.3.9",
            killed=18,
            survived=2,
            timeout=1,
            survivors=(survivor,),
        )
        self.assertEqual(rec.total, 21)
        self.assertEqual(rec.mutation_score_pct, 90.5)
        self.assertEqual(
            rec.cache_key,
            MutationCacheKey("status_page/git_metrics.py", _HEX_1, _HEX_2, "cosmic-ray:8.3.9"),
        )
        serialized = rec.to_dict()
        self.assertEqual(serialized["total"], 21)
        self.assertEqual(serialized["mutationScorePct"], 90.5)
        self.assertEqual(ModuleMutationRecord.from_dict(serialized), rec)

    def test_validation_rejects_invalid_inputs_and_enforces_immutability(self) -> None:
        with self.assertRaises(ValueError):
            validate_git_sha("abc123")
        with self.assertRaises(ValueError):
            SurvivingMutant(line=0, operator="op", summary="diff")
        with self.assertRaises(ValueError):
            ModuleMutationRecord(
                path="a.py", package="pkg", evaluated_sha=_SHA_A, evaluated_at=datetime(2026, 12, 9, 10, 0),
                module_sha256=_HEX_1, test_suite_sha256=_HEX_2, tool_version="cosmic-ray:8.3.9",
                killed=1, survived=0, timeout=0, survivors=(),
            )
        too_many = tuple(SurvivingMutant(i + 1, "op", "s") for i in range(MAX_SURVIVORS_PER_MODULE + 1))
        with self.assertRaises(ValueError):
            ModuleMutationRecord(
                path="a.py", package="pkg", evaluated_sha=_SHA_A, evaluated_at=_TS,
                module_sha256=_HEX_1, test_suite_sha256=_HEX_2, tool_version="cosmic-ray:8.3.9",
                killed=0, survived=len(too_many), timeout=0, survivors=too_many,
            )
        survivor = SurvivingMutant(line=5, operator="op", summary="s")
        with self.assertRaises(FrozenInstanceError):
            survivor.line = 6  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
