from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.boundaries import ActiveForecasterEntry, IssuedForecastRecord
from forecasting.boundaries.candidates import CandidateRecord, CandidateRegistry, CandidateSeriesScore
from forecasting.candidate_store import InMemoryCandidateRegistryStore
from forecasting.canonical import ScheduleRuleError
from forecasting.forecast_log import InMemoryForecastLogStore
from forecasting.models import ArtifactProvenance, SeriesRef
from forecasting.promotion import (
    DEFAULT_MIN_EVALUATED_SLOTS,
    PromotionOutcome,
    PromotionPolicy,
    evaluate_candidates,
    promote_best_forecaster,
    sync_artifact_from_gcs,
)
from forecasting.registry import default_registry
from forecasting.runner import ForecasterResolver
from forecasting.schedule_store import InMemoryForecasterScheduleStore
from forecasting.tests.fakes import FakeObjectStore

_PT = ZoneInfo("America/Los_Angeles")
_SUN_1700_PT = int(datetime(2026, 11, 8, 17, 0, 0, tzinfo=_PT).timestamp())
_MON_1200_PT = int(datetime(2026, 11, 9, 12, 0, 0, tzinfo=_PT).timestamp())
_SAT_0000_PT = int(datetime(2026, 11, 7, 0, 0, 0, tzinfo=_PT).timestamp())
_SHA = "c" * 64
_START = _SAT_0000_PT - 7 * 86_400
_END = _SAT_0000_PT
_NOW = _SUN_1700_PT + 15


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
    hp_slots: int = 4500,
    nz_slots: int = 4500,
    include_nz: bool = True,
) -> CandidateRecord:
    scores = [CandidateSeriesScore("heatpump/fleet_total", hp_slots, max(hp_slots, 4500), hp_pinball, hp_abs, mean_pinball_kw=0.5)]
    if include_nz:
        scores.append(CandidateSeriesScore("nz_emi/total/NZ", nz_slots, max(nz_slots, 4500), nz_pinball, nz_abs, mean_pinball_kw=20.0))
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
    def test_ranking_by_geometric_mean_normalized_pinball_equal_relative_weight_and_tie_break(self) -> None:
        reg = default_registry()
        c_pers = _cand(model_name="persistence", hp_pinball=0.20, nz_pinball=0.01)
        c_hp_imp = _cand(model_name="seasonal_quantile", hp_pinball=0.18, nz_pinball=0.01)
        c_nz_imp = _cand(
            model_name="persistence",
            forecaster_id="pers-art@1",
            artifact_id="art-1",
            artifact_gcs_uri="gs://bucket/backtest-artifacts/art-1",
            hp_pinball=0.20,
            nz_pinball=0.009,
        )
        ev = evaluate_candidates(CandidateRegistry(candidates=(c_pers, c_hp_imp, c_nz_imp)), reg, now_utc=_NOW)
        self.assertEqual([e.candidate.forecaster_id for e in ev], ["pers-art@1", "seasonal_quantile@1", "persistence@1"])
        self.assertTrue(all(e.eligible for e in ev))
        expected_imp_score = math.sqrt(0.18 * 0.01)
        self.assertAlmostEqual(ev[0].mean_normalized_pinball_pct or 0.0, expected_imp_score)
        self.assertAlmostEqual(ev[1].mean_normalized_pinball_pct or 0.0, expected_imp_score)

        c_nz_strong = _cand(model_name="seasonal_quantile", hp_pinball=0.20, nz_pinball=0.005)
        c_hp_slight = _cand(model_name="persistence", hp_pinball=0.19, nz_pinball=0.015)
        ev_scale = evaluate_candidates(CandidateRegistry(candidates=(c_nz_strong, c_hp_slight)), reg, now_utc=_NOW)
        self.assertEqual(ev_scale[0].candidate.model_name, "seasonal_quantile")

    def test_min_evaluated_slots_default_rejects_short_windows_and_accepts_14_days(self) -> None:
        reg = default_registry()
        self.assertEqual(DEFAULT_MIN_EVALUATED_SLOTS, 4032)
        self.assertEqual(PromotionPolicy().min_evaluated_slots, 4032)
        for short_slots in (288, 2016, 4031):
            ev_short = evaluate_candidates(
                CandidateRegistry(candidates=(_cand(hp_slots=short_slots, nz_slots=4032),)), reg, now_utc=_NOW
            )
            self.assertFalse(ev_short[0].eligible)
            self.assertTrue(any("evaluated_slots" in r for r in ev_short[0].reasons))
        ev_ok = evaluate_candidates(
            CandidateRegistry(candidates=(_cand(hp_slots=4032, nz_slots=4032),)), reg, now_utc=_NOW
        )
        self.assertTrue(ev_ok[0].eligible)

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


class PromoteBestForecasterTest(unittest.TestCase):
    def _seed_active(self, sched: InMemoryForecasterScheduleStore, *, model: str = "persistence") -> ActiveForecasterEntry:
        return sched.append(
            ActiveForecasterEntry(_SAT_0000_PT, f"{model}@1", model, "1", recorded_at_utc=_SAT_0000_PT, reason="init")
        )

    def test_no_registry_no_eligible_and_already_active(self) -> None:
        reg = default_registry()
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        clock = FakeClock(datetime.fromtimestamp(_NOW, tz=timezone.utc))
        art = InMemoryForecasterStore(reg)

        d0 = promote_best_forecaster(InMemoryCandidateRegistryStore(), sched, flog, reg, art, clock)
        self.assertEqual(d0.outcome, PromotionOutcome.NO_REGISTRY)

        c_bad = _cand(hp_abs=12.0)
        d1 = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_bad,))), sched, flog, reg, art, clock
        )
        self.assertEqual(d1.outcome, PromotionOutcome.NO_ELIGIBLE_CANDIDATES)

        self._seed_active(sched, model="persistence")
        c_pers = _cand(model_name="persistence", hp_pinball=0.20, nz_pinball=0.20)
        d2 = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_pers,))), sched, flog, reg, art, clock
        )
        self.assertEqual(d2.outcome, PromotionOutcome.ALREADY_ACTIVE)
        self.assertEqual(len(sched.list_entries()), 1)

    def test_hysteresis_race_free_sunday_slot_and_weekday_guard(self) -> None:
        reg = default_registry()
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        self._seed_active(sched, model="persistence")
        flog.record_many([
            IssuedForecastRecord("heatpump/fleet_total", _SUN_1700_PT, 3600, 0.999, "persistence@1", "persistence", "1", 500.0, _SUN_1700_PT + 5)
        ])
        clock = FakeClock(datetime.fromtimestamp(_NOW, tz=timezone.utc))
        art = InMemoryForecasterStore(reg)

        c_pers = _cand(model_name="persistence", hp_pinball=0.20, nz_pinball=0.20)
        c_sq_close = _cand(model_name="seasonal_quantile", hp_pinball=0.199, nz_pinball=0.199)
        d_hold = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_pers, c_sq_close))), sched, flog, reg, art, clock
        )
        self.assertEqual(d_hold.outcome, PromotionOutcome.BELOW_IMPROVEMENT_MARGIN)

        sq_sched = InMemoryForecasterScheduleStore()
        self._seed_active(sq_sched, model="seasonal_quantile")
        d_zero = promote_best_forecaster(
            InMemoryCandidateRegistryStore(
                CandidateRegistry(
                    candidates=(
                        _cand(model_name="persistence", hp_pinball=0.0, nz_pinball=0.0),
                        _cand(model_name="seasonal_quantile", hp_pinball=0.0, nz_pinball=0.0),
                    )
                )
            ),
            sq_sched,
            flog,
            reg,
            art,
            clock,
        )
        self.assertEqual(d_zero.outcome, PromotionOutcome.BELOW_IMPROVEMENT_MARGIN)

        c_sq_win = _cand(model_name="seasonal_quantile", hp_pinball=0.198, nz_pinball=0.198)
        mon_clock = FakeClock(datetime.fromtimestamp(_MON_1200_PT, tz=timezone.utc))
        store = InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_pers, c_sq_win)))
        d_dry = promote_best_forecaster(store, sched, flog, reg, art, mon_clock, dry_run=True)
        self.assertEqual(d_dry.outcome, PromotionOutcome.DRY_RUN_WOULD_PROMOTE)
        self.assertEqual(len(sched.list_entries()), 1)
        with self.assertRaises(ScheduleRuleError):
            promote_best_forecaster(store, sched, flog, reg, art, mon_clock, dry_run=False)
        self.assertEqual(len(sched.list_entries()), 1)

        d_prom = promote_best_forecaster(store, sched, flog, reg, art, clock)
        self.assertEqual(d_prom.outcome, PromotionOutcome.PROMOTED)
        self.assertEqual(d_prom.effective_from_utc, _SUN_1700_PT + INTERVAL_SECONDS)
        self.assertEqual(d_prom.promoted_entry.model_name if d_prom.promoted_entry else None, "seasonal_quantile")
        self.assertIn("geomean norm pinball", d_prom.promoted_entry.reason if d_prom.promoted_entry else "")
        self.assertAlmostEqual(d_prom.relative_improvement or 0.0, 0.01)
        self.assertIn("outcome", d_prom.to_dict())

        nz_sched = InMemoryForecasterScheduleStore()
        self._seed_active(nz_sched, model="persistence")
        c_base = _cand(model_name="persistence", hp_pinball=0.20, nz_pinball=0.01)
        c_nz_win = _cand(model_name="seasonal_quantile", hp_pinball=0.20, nz_pinball=0.009)
        d_nz = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_base, c_nz_win))),
            nz_sched, flog, reg, art, clock,
        )
        self.assertEqual(d_nz.outcome, PromotionOutcome.PROMOTED)
        self.assertAlmostEqual(d_nz.relative_improvement or 0.0, 1.0 - math.sqrt(0.9))

    def test_artifact_sync_verification_fast_path_and_corruption_fail_closed(self) -> None:
        reg = default_registry()
        clock = FakeClock(datetime.fromtimestamp(_NOW, tz=timezone.utc))
        bucket = "gs://test-bucket/backtest-artifacts"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_store = LocalForecasterStore(root / "src_models", reg)
            src_store.save(
                PersistenceForecaster(max_staleness_seconds=1800),
                ArtifactProvenance(
                    "pers-art-1",
                    (SeriesRef("heatpump", "fleet_total"), SeriesRef("nz_emi", "total", "NZ")),
                    _START, 3600, 0.999, _END,
                ),
            )
            obj = FakeObjectStore()
            obj.rsync(src_store.artifact_dir("pers-art-1"), f"{bucket}/pers-art-1")

            dst_store = LocalForecasterStore(root / "dst_models", reg)
            sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
            c_art = _cand(
                model_name="persistence",
                forecaster_id="pers-art-1@1",
                artifact_id="pers-art-1",
                artifact_gcs_uri=f"{bucket}/pers-art-1",
                hp_pinball=0.10,
                nz_pinball=0.10,
            )
            c_store = InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_art,)))
            d = promote_best_forecaster(
                c_store, sched, flog, reg, dst_store, clock, object_store=obj, artifact_bucket_uri=bucket
            )
            self.assertEqual(d.outcome, PromotionOutcome.PROMOTED)
            self.assertEqual(d.synced_artifact_id, "pers-art-1")
            assert d.promoted_entry is not None
            resolved = ForecasterResolver(reg, dst_store).resolve(d.promoted_entry)
            self.assertEqual(resolved.spec.name, "persistence")

            rsync_before = len(obj.calls)
            self.assertFalse(sync_artifact_from_gcs(c_art, dst_store, reg, object_store=obj, artifact_bucket_uri=bucket))
            self.assertEqual(len(obj.calls), rsync_before)

            c_no_uri = _cand(
                model_name="persistence", forecaster_id="pers-art-1@1", artifact_id="pers-art-1",
                artifact_gcs_uri=None, hp_pinball=0.10, nz_pinball=0.10,
            )
            fb_store = LocalForecasterStore(root / "fb_models", reg)
            self.assertTrue(sync_artifact_from_gcs(c_no_uri, fb_store, reg, object_store=obj, artifact_bucket_uri=bucket))
            with self.assertRaises(ValueError):
                sync_artifact_from_gcs(_cand(), fb_store, reg, object_store=obj, artifact_bucket_uri=bucket)
            with self.assertRaises(ValueError):
                sync_artifact_from_gcs(c_no_uri, InMemoryForecasterStore(reg), reg, object_store=obj, artifact_bucket_uri=bucket)
            with self.assertRaises(ValueError):
                sync_artifact_from_gcs(c_no_uri, LocalForecasterStore(root / "empty_models", reg), reg, object_store=obj, artifact_bucket_uri=None)

            back_sched = InMemoryForecasterScheduleStore()
            self._seed_active(back_sched, model="seasonal_quantile")
            back_store = LocalForecasterStore(root / "back_models", reg)
            with self.assertRaises(ScheduleRuleError):
                promote_best_forecaster(
                    c_store, back_sched, flog, reg, back_store, clock,
                    object_store=obj, artifact_bucket_uri=bucket, effective_from_utc=_SAT_0000_PT,
                )
            self.assertFalse(back_store.artifact_dir("pers-art-1").exists())

            c_mismatch = _cand(
                model_name="seasonal_quantile",
                forecaster_id="pers-art-1@1",
                artifact_id="pers-art-1",
                artifact_gcs_uri=f"{bucket}/pers-art-1",
                hp_pinball=0.05,
                nz_pinball=0.05,
            )
            mismatch_store = LocalForecasterStore(root / "mismatch_models", reg)
            with self.assertRaises(ValueError):
                sync_artifact_from_gcs(c_mismatch, mismatch_store, reg, object_store=obj, artifact_bucket_uri=bucket)
            self.assertFalse(mismatch_store.artifact_dir("pers-art-1").exists())

            obj.objects[f"{bucket}/pers-art-1/payload.bin"] = b"corrupted-bytes"
            bad_store = LocalForecasterStore(root / "bad_models", reg)
            bad_sched = InMemoryForecasterScheduleStore()
            with self.assertRaises(ValueError):
                promote_best_forecaster(
                    c_store, bad_sched, flog, reg, bad_store, clock, object_store=obj, artifact_bucket_uri=bucket
                )
            self.assertEqual(bad_sched.list_entries(), ())
            self.assertFalse(bad_store.artifact_dir("pers-art-1").exists())

    def test_horizon_presets_source_balanced_scoring_cooldown_and_can_predict(self) -> None:
        from forecasting.canonical import (
            CanonicalSeriesTarget,
            HORIZON_1H_SECONDS,
            HORIZON_1M_SECONDS,
            HORIZON_1W_SECONDS,
        )
        from forecasting.promotion import default_promotion_policy

        p1h = default_promotion_policy(HORIZON_1H_SECONDS)
        p1w = default_promotion_policy(HORIZON_1W_SECONDS)
        p1m = default_promotion_policy(HORIZON_1M_SECONDS)
        self.assertEqual((p1h.min_evaluated_slots, p1h.switch_cooldown_seconds), (4032, 0))
        self.assertEqual((p1w.min_evaluated_slots, p1w.switch_cooldown_seconds), (17280, 14 * 86400))
        self.assertEqual((p1m.min_evaluated_slots, p1m.switch_cooldown_seconds), (51840, 30 * 86400))

        reg = default_registry()
        targets = (
            CanonicalSeriesTarget(SeriesRef("heatpump", "fleet_total"), "HP", "HP"),
            CanonicalSeriesTarget(SeriesRef("nz_emi", "region", "NI"), "NI", "NI"),
            CanonicalSeriesTarget(SeriesRef("nz_emi", "region", "SI"), "SI", "SI"),
        )
        c_balanced = CandidateRecord(
            forecaster_id="seasonal_quantile@1", model_name="seasonal_quantile", model_version="1", params=(),
            artifact_id=None, artifact_gcs_uri=None, horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999,
            run_id="r-bal", run_mode="verify", spec_sha256=_SHA, subset_start_utc=_START, subset_end_utc=_END,
            evaluated_at_utc=_NOW - 600,
            series_scores=(
                CandidateSeriesScore("heatpump/fleet_total", 4500, 4500, 0.0, 0.0),
                CandidateSeriesScore("nz_emi/region/NI", 4500, 4500, 0.10, 0.0),
                CandidateSeriesScore("nz_emi/region/SI", 4500, 4500, 0.40, 0.0),
            ),
        )
        ev = evaluate_candidates(
            CandidateRegistry(candidates=(c_balanced,)), reg, now_utc=_NOW, policy=PromotionPolicy(targets=targets)
        )
        self.assertTrue(ev[0].eligible)
        self.assertAlmostEqual(ev[0].mean_normalized_pinball_pct or 0.0, (1e-6 * 0.10 * 0.40) ** (1.0 / 3.0))

        c_bad_1m = _cand(model_name="diurnal_ratio", horizon_seconds=HORIZON_1M_SECONDS, hp_slots=52000, nz_slots=52000)
        ev_1m = evaluate_candidates(CandidateRegistry(candidates=(c_bad_1m,)), reg, now_utc=_NOW, policy=p1m)
        self.assertFalse(ev_1m[0].eligible)
        self.assertTrue(any("cannot predict" in r for r in ev_1m[0].reasons))

        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        sched.append(ActiveForecasterEntry(_SAT_0000_PT, "persistence@1", "persistence", "1", horizon_seconds=HORIZON_1W_SECONDS))
        c_1w_pers = _cand(model_name="persistence", horizon_seconds=HORIZON_1W_SECONDS, hp_slots=18000, nz_slots=18000, hp_pinball=0.30, nz_pinball=0.30)
        c_1w_sq = _cand(model_name="seasonal_quantile", horizon_seconds=HORIZON_1W_SECONDS, hp_slots=18000, nz_slots=18000, hp_pinball=0.10, nz_pinball=0.10)
        c_store = InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_1w_pers, c_1w_sq)))
        clock = FakeClock(datetime.fromtimestamp(_NOW, tz=timezone.utc))
        d_cool = promote_best_forecaster(c_store, sched, flog, reg, InMemoryForecasterStore(reg), clock, policy=p1w)
        self.assertEqual(d_cool.outcome, PromotionOutcome.COOLDOWN_ACTIVE)

        two_weeks_timer = _SAT_0000_PT + 14 * 86400 - 270
        c_1w_pers2 = _cand(model_name="persistence", horizon_seconds=HORIZON_1W_SECONDS, hp_slots=18000, nz_slots=18000, hp_pinball=0.30, nz_pinball=0.30, evaluated_at_utc=two_weeks_timer - 3600)
        c_1w_sq2 = _cand(model_name="seasonal_quantile", horizon_seconds=HORIZON_1W_SECONDS, hp_slots=18000, nz_slots=18000, hp_pinball=0.10, nz_pinball=0.10, evaluated_at_utc=two_weeks_timer - 3600)
        c_store2 = InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_1w_pers2, c_1w_sq2)))
        d_ready = promote_best_forecaster(
            c_store2, sched, flog, reg, InMemoryForecasterStore(reg),
            FakeClock(datetime.fromtimestamp(two_weeks_timer, tz=timezone.utc)), policy=p1w,
        )
        self.assertEqual(d_ready.outcome, PromotionOutcome.PROMOTED)
        self.assertEqual(d_ready.effective_from_utc, _SAT_0000_PT + 14 * 86400)

    def test_warmup_series_auto_graduates_per_horizon(self) -> None:
        from forecasting.canonical import CanonicalSeriesTarget, PromotionRole

        reg = default_registry()
        warm_id = "nz_emi/region/West Coast"
        targets = (
            CanonicalSeriesTarget(SeriesRef("heatpump", "fleet_total"), "HP", "HP"),
            CanonicalSeriesTarget(SeriesRef("nz_emi", "total", "NZ"), "NZ", "NZ"),
            CanonicalSeriesTarget(SeriesRef("nz_emi", "region", "West Coast"), "WC", "WC", promotion_role=PromotionRole.WARMUP),
        )
        policy = PromotionPolicy(targets=targets)
        self.assertEqual(policy.required_series_ids, ("heatpump/fleet_total", "nz_emi/total/NZ"))
        clock = FakeClock(datetime.fromtimestamp(_NOW, tz=timezone.utc))

        c_immature = CandidateRecord(
            forecaster_id="seasonal_quantile@1", model_name="seasonal_quantile", model_version="1", params=(),
            artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600, target_quantile=0.999,
            run_id="r-warm", run_mode="verify", spec_sha256=_SHA, subset_start_utc=_START, subset_end_utc=_END,
            evaluated_at_utc=_NOW - 600,
            series_scores=(
                CandidateSeriesScore("heatpump/fleet_total", 4500, 4500, 0.20, 0.0),
                CandidateSeriesScore("nz_emi/total/NZ", 4500, 4500, 0.10, 0.0),
                CandidateSeriesScore(warm_id, 500, 500, 0.05, 0.0),
            ),
        )
        d_warm = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_immature,))),
            InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), reg, InMemoryForecasterStore(reg),
            clock, policy=policy, dry_run=True,
        )
        self.assertEqual(d_warm.outcome, PromotionOutcome.DRY_RUN_WOULD_PROMOTE)
        self.assertEqual((d_warm.graduated_series_ids, d_warm.warmup_series_ids), ((), (warm_id,)))
        assert d_warm.winner is not None
        self.assertAlmostEqual(d_warm.winner.mean_normalized_pinball_pct or 0.0, math.sqrt(0.20 * 0.10))

        c_mature = CandidateRecord(
            forecaster_id="seasonal_quantile@1", model_name="seasonal_quantile", model_version="1", params=(),
            artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600, target_quantile=0.999,
            run_id="r-grad", run_mode="verify", spec_sha256=_SHA, subset_start_utc=_START, subset_end_utc=_END,
            evaluated_at_utc=_NOW - 600,
            series_scores=(
                CandidateSeriesScore("heatpump/fleet_total", 4500, 4500, 0.20, 0.0),
                CandidateSeriesScore("nz_emi/total/NZ", 4500, 4500, 0.10, 0.0),
                CandidateSeriesScore(warm_id, 4500, 4500, 0.05, 0.0),
            ),
        )
        c_missing_warm = _cand(model_name="persistence", hp_pinball=0.01, nz_pinball=0.01)
        d_grad = promote_best_forecaster(
            InMemoryCandidateRegistryStore(CandidateRegistry(candidates=(c_mature, c_missing_warm))),
            InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), reg, InMemoryForecasterStore(reg),
            clock, policy=policy, dry_run=True,
        )
        self.assertEqual((d_grad.graduated_series_ids, d_grad.warmup_series_ids), ((warm_id,), ()))
        assert d_grad.winner is not None
        self.assertEqual(d_grad.winner.candidate.model_name, "seasonal_quantile")
        self.assertAlmostEqual(d_grad.winner.mean_normalized_pinball_pct or 0.0, (0.20 * 0.10 * 0.05) ** (1.0 / 3.0))


if __name__ == "__main__":
    unittest.main()
