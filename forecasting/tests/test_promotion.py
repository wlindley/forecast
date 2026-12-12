"""Boundary unit tests for `forecasting.promotion`."""
from __future__ import annotations

import unittest

from forecasting.boundaries.candidates import CandidateRecord, CandidateRegistry, CandidateSeriesScore
from forecasting.promotion import PromotionPolicy, evaluate_candidates
from forecasting.registry import default_registry

_SHA = "c" * 64
_START = 1_762_000_200
_END = _START + 7 * 86_400
_NOW = _END + 3600


def _cand(
    *,
    model_name: str = "persistence",
    model_version: str = "1",
    forecaster_id: str | None = None,
    params: tuple[tuple[str, str | int | float | bool], ...] = (),
    artifact_id: str | None = None,
    artifact_gcs_uri: str | None = None,
    horizon_seconds: int = 3600,
    target_quantile: float = 0.999,
    evaluated_at_utc: int = _NOW - 600,
    hp_pinball: float | None = 0.30,
    nz_pinball: float | None = 0.20,
    hp_abs: float | None = 0.0,
    nz_abs: float | None = 0.0,
    hp_slots: int = 500,
    nz_slots: int = 500,
    include_nz: bool = True,
) -> CandidateRecord:
    scores = [CandidateSeriesScore("heatpump/fleet_total", hp_slots, max(hp_slots, 500), hp_pinball, hp_abs, mean_pinball_kw=0.5)]
    if include_nz:
        scores.append(CandidateSeriesScore("nz_emi/total/NZ", nz_slots, max(nz_slots, 500), nz_pinball, nz_abs, mean_pinball_kw=20.0))
    return CandidateRecord(
        forecaster_id=forecaster_id or f"{model_name}@{model_version}",
        model_name=model_name,
        model_version=model_version,
        params=params,
        artifact_id=artifact_id,
        artifact_gcs_uri=artifact_gcs_uri,
        horizon_seconds=horizon_seconds,
        target_quantile=target_quantile,
        run_id="run-canonical",
        run_mode="verify",
        spec_sha256=_SHA,
        subset_start_utc=_START,
        subset_end_utc=_END,
        evaluated_at_utc=evaluated_at_utc,
        series_scores=tuple(scores),
    )


class EvaluateCandidatesTest(unittest.TestCase):
    def test_ranking_by_equal_weighted_normalized_pinball_and_tie_break(self) -> None:
        reg = default_registry()
        c_pers = _cand(model_name="persistence", hp_pinball=0.40, nz_pinball=0.10)  # mean 0.25
        c_sq = _cand(model_name="seasonal_quantile", hp_pinball=0.25, nz_pinball=0.125)  # mean 0.1875
        c_art = _cand(
            model_name="persistence",
            forecaster_id="pers-art@1",
            artifact_id="art-1",
            artifact_gcs_uri="gs://bucket/backtest-artifacts/art-1",
            hp_pinball=0.125,
            nz_pinball=0.25,  # mean 0.1875 (exact binary tie; "persistence" < "seasonal_quantile")
        )
        ev = evaluate_candidates(CandidateRegistry(candidates=(c_pers, c_sq, c_art)), reg, now_utc=_NOW)
        self.assertEqual([e.candidate.forecaster_id for e in ev], ["pers-art@1", "seasonal_quantile@1", "persistence@1"])
        self.assertTrue(all(e.eligible for e in ev))
        self.assertAlmostEqual(ev[0].mean_normalized_pinball_pct or 0.0, 0.1875)

    def test_ineligibility_reasons_for_each_guardrail(self) -> None:
        reg = default_registry()
        cases = [
            (_cand(horizon_seconds=7200), "horizon"),
            (_cand(target_quantile=0.95), "quantile"),
            (_cand(evaluated_at_utc=_NOW - 31 * 86_400), "stale"),
            (_cand(include_nz=False), "missing series"),
            (_cand(hp_slots=100), "evaluated_slots"),
            (_cand(hp_pinball=None), "normalized_pinball_pct"),
            (_cand(nz_abs=5.1), "abstention"),
            (_cand(model_name="unknown_model"), "not registered"),
            (_cand(model_name="persistence", model_version="99"), "version"),
            (_cand(model_name="persistence", params=(("bad_param", 1),)), "instantiate"),
            (_cand(model_name="unknown_model", artifact_id="a1"), "codec"),
        ]
        for cand, expected_substr in cases:
            ev = evaluate_candidates(CandidateRegistry(candidates=(cand,)), reg, now_utc=_NOW)
            self.assertEqual(len(ev), 1)
            self.assertFalse(ev[0].eligible, f"Expected ineligible for {expected_substr}")
            self.assertTrue(any(expected_substr in r for r in ev[0].reasons), f"Expected {expected_substr!r} in {ev[0].reasons}")

    def test_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            PromotionPolicy(max_abstention_rate_pct=101.0)
        with self.assertRaises(ValueError):
            PromotionPolicy(min_relative_improvement=1.0)
        with self.assertRaises(ValueError):
            PromotionPolicy(min_evaluated_slots=0)
        with self.assertRaises(ValueError):
            PromotionPolicy(max_candidate_age_seconds=0)


if __name__ == "__main__":
    unittest.main()
