"""Unit tests for `code_review.models` and `code_review.pricing`."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from code_review.models import (
    DIMENSION_IDS,
    AuditRecord,
    CacheKey,
    D1Proxy,
    D2Proxy,
    D3Proxy,
    D4Proxy,
    DimensionScore,
    Finding,
    ModuleProxies,
    ModuleReview,
    Polarity,
    QuotaUsage,
    SpendEntry,
    TokenUsage,
)
from code_review.pricing import estimate_usd, rates_for_model


def _sample_proxies() -> ModuleProxies:
    return ModuleProxies(
        d1=D1Proxy(depth_ratio=8.5, public_symbol_count=4, pass_through_count=0, boundary_violation_count=0),
        d2=D2Proxy(sloc=120, hotspot_rank=0.45, weighted_revisions=2.1, relative_churn=0.8, over_limit_function_count=0),
        d3=D3Proxy(
            test_path="code_review/tests/test_models.py", test_method_count=6,
            branch_coverage_pct=92.5, test_hygiene_violation_count=0,
            zero_assertion_test_count=0, private_attr_access_count=0,
        ),
        d4=D4Proxy(public_signature_weight=12, frozen_dataclass_count=3, enum_count=1, typed_public_ratio=1.0, has_explicit_all=True),
    )


class ModelsAndPricingTest(unittest.TestCase):
    def test_finding_and_dimension_score_validate_bounds_and_round_trip(self) -> None:
        finding = Finding("code_review/models.py", 10, 12, "class Finding:", "Frozen value object.", Polarity.STRENGTH)
        self.assertEqual(Finding.from_dict(finding.to_dict()), finding)
        score = DimensionScore(level=4, anchor_label="Solid", findings=(finding,))
        self.assertEqual(DimensionScore.from_dict(score.to_dict()), score)
        untested = DimensionScore(level=None, anchor_label="Untested")
        self.assertEqual(DimensionScore.from_dict(untested.to_dict()), untested)

        with self.assertRaises(ValueError):
            Finding("../escape.py", 1, 1, "x", "bad", Polarity.CONCERN)
        with self.assertRaises(ValueError):
            Finding("a.py", 5, 3, "x", "bad range", Polarity.CONCERN)
        with self.assertRaises(ValueError):
            DimensionScore(level=6, anchor_label="Deep")
        with self.assertRaises(ValueError):
            DimensionScore(level=3, anchor_label="Adequate", findings=(finding,) * 4)

    def test_module_review_cache_key_spend_and_audit_round_trip(self) -> None:
        now = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)
        scores = {dim: DimensionScore(4, "Solid") for dim in DIMENSION_IDS}
        review = ModuleReview(
            path="code_review/models.py", package="code_review", evaluated_sha="170090b",
            evaluated_at=now, model_id="claude-opus-5-5-medium", rubric_version="1.0.0",
            hotspot_rank=0.45, sloc=120, scores=scores, proxies=_sample_proxies(),
        )
        self.assertEqual(ModuleReview.from_dict(review.to_dict()), review)
        with self.assertRaises(TypeError):
            review.scores["d1_module_depth"] = DimensionScore(1, "Shallow")  # type: ignore[index]

        key = CacheKey("u1", "c1", "1.0.0", "p1", "claude-opus-5-5-medium")
        self.assertEqual(CacheKey.from_dict(key.to_dict()), key)
        spend = SpendEntry(now, "claude-opus-5-5-medium", 1000, 200, 0.03)
        self.assertEqual(SpendEntry.from_dict(spend.to_dict()), spend)
        audit = AuditRecord(now, "code_review/models.py", "claude-opus-5-5-medium", "1.0.0", True, 1)
        self.assertEqual(AuditRecord.from_dict(audit.to_dict()), audit)

    def test_quota_usage_and_pricing_calculations(self) -> None:
        quota = QuotaUsage(claude_weekly_used_pct=42.5, claude_five_hour_used_pct=75.0)
        self.assertEqual(quota.claude_max_used_pct, 75.0)
        self.assertTrue(quota.exceeds_claude_limit(75.0))
        self.assertFalse(quota.exceeds_claude_limit(80.0))
        self.assertFalse(QuotaUsage(None, None).exceeds_claude_limit(75.0))

        usage = TokenUsage(input_tokens=20_000, output_tokens=2_000, cache_read_tokens=10_000)
        self.assertEqual(usage.add(TokenUsage(100, 50, 0)), TokenUsage(20_100, 2_050, 10_000))
        self.assertGreater(estimate_usd("claude-opus-5-5-medium", usage), estimate_usd("claude-sonnet-5-5-medium", usage))
        self.assertGreater(estimate_usd("claude-sonnet-5-5-medium", usage), estimate_usd("gemini-4-neon-medium", usage))
        self.assertEqual(rates_for_model("unknown-model").input_per_m, 5.0)


if __name__ == "__main__":
    unittest.main()
