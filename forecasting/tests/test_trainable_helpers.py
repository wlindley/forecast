from __future__ import annotations

import json
import math
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.models import ForecastContext, HistoryPoint, SeriesHistory, SeriesRef
from forecasting.trainable import (
    NUM_FEATURES,
    EvtConformalTail,
    build_direct_dataset,
    build_diurnal_profile,
    cold_start_tail,
    decode_v1_json,
    decode_versioned_json,
    deserialize_series_tails,
    encode_versioned_json,
    extract_series_grid,
    fit_evt_conformal_tail,
    fit_family_conformal_tails,
    local_time_features,
    lookup_diurnal_baseline,
    make_time_blocked_folds,
    predict_tail_quantile,
    select_series_tail,
    series_family,
    serialize_series_tails,
)

_T0 = 1_764_547_200
_DAY = 86_400


def _make_context(
    series: SeriesRef,
    n_steps: int,
    *,
    tz_name: str = "UTC",
    entities: int = 10,
    base_kw: float = 100.0,
    amp_kw: float = 20.0,
    normalize_flag: bool | None = None,
) -> ForecastContext:
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = _T0 + i * INTERVAL_SECONDS
        val = base_kw + amp_kw * math.sin(2.0 * math.pi * (i % 288) / 288.0)
        pts.append(HistoryPoint(timestamp_utc=ts, load_kw=val, active_entities=entities))
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(
        series=series,
        as_of_utc=as_of,
        timezone=tz_name,
        target=hist,
        normalize_by_active_entities=normalize_flag,
    )


class TrainableHelpersTest(unittest.TestCase):
    def test_extract_series_grid_guards_synthetic_mc_active_entities_one(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        ctx_real = _make_context(hp, 48, entities=50, base_kw=500.0, normalize_flag=True)
        grid_real = extract_series_grid(ctx_real, 48 * INTERVAL_SECONDS, normalize_by_active_entities=True)
        self.assertTrue(grid_real.use_norm)
        self.assertAlmostEqual(grid_real.scale, 50.0)
        self.assertAlmostEqual(float(grid_real.values[0]), 10.0)

        ctx_mc = _make_context(hp, 48, entities=1, base_kw=500.0, normalize_flag=True)
        grid_mc = extract_series_grid(ctx_mc, 48 * INTERVAL_SECONDS, normalize_by_active_entities=True)
        self.assertFalse(grid_mc.use_norm)
        self.assertAlmostEqual(grid_mc.scale, 1.0)
        self.assertAlmostEqual(float(grid_mc.values[0]), 500.0)

    def test_local_time_features_handles_auckland_dst_transition(self) -> None:
        tz = ZoneInfo("Pacific/Auckland")
        dst_start = 1_758_981_600
        ts = dst_start + np.arange(288, dtype=np.int64) * INTERVAL_SECONDS
        lt = local_time_features(ts, tz)
        self.assertEqual(lt.tod_slots.size, 288)
        self.assertTrue(np.all((lt.tod_slots >= 0) & (lt.tod_slots < 288)))
        self.assertTrue(np.all((lt.dow >= 0) & (lt.dow < 7)))

    def test_diurnal_profile_and_lookup(self) -> None:
        nz = SeriesRef("nz_emi", "total", key="NZ")
        ctx = _make_context(nz, 288 * 5, tz_name="Pacific/Auckland", entities=1, base_kw=4000.0, amp_kw=500.0)
        grid = extract_series_grid(ctx, 5 * _DAY, normalize_by_active_entities=False)
        tz = ZoneInfo("Pacific/Auckland")
        lt = local_time_features(grid.timestamps_utc, tz)
        profile = build_diurnal_profile(lt.tod_slots, lt.is_weekend, grid.values)
        val = lookup_diurnal_baseline(profile, int(grid.timestamps_utc[0]), tz)
        self.assertTrue(math.isfinite(val))
        self.assertGreater(val, 3000.0)

    def test_build_direct_dataset_multi_series_and_signed_load(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        nz = SeriesRef("nz_emi", "total", key="NZ")
        ctx1 = _make_context(hp, 288 * 4, entities=20, base_kw=-10.0, amp_kw=25.0)
        ctx2 = _make_context(nz, 288 * 4, tz_name="Pacific/Auckland", entities=1, base_kw=4500.0, amp_kw=300.0)
        ds = build_direct_dataset((ctx1, ctx2), horizon_seconds=3600, lookback_seconds=4 * _DAY, stride_seconds=3600)
        self.assertEqual(ds.features.shape[1], NUM_FEATURES)
        self.assertGreater(ds.targets.size, 100)
        self.assertTrue(np.all(np.isfinite(ds.features)))
        self.assertTrue(np.all(np.isfinite(ds.targets)))
        self.assertEqual(set(ds.series_indices.tolist()), {0, 1})

    def test_make_time_blocked_folds_enforces_embargo(self) -> None:
        ts = _T0 + np.arange(200, dtype=np.int64) * 3600
        embargo = 3600 * 4
        folds = make_time_blocked_folds(ts, n_folds=3, embargo_seconds=embargo)
        self.assertEqual(len(folds), 3)
        for fold in folds:
            max_train = int(ts[fold.train_idx].max())
            min_val = int(ts[fold.val_idx].min())
            self.assertLessEqual(max_train, min_val - embargo)

    def test_evt_conformal_tail_fit_predict_bounds_and_json_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        scores = rng.standard_t(df=4.0, size=600)
        ts = _T0 + np.arange(600, dtype=np.int64) * 3600
        tail = fit_evt_conformal_tail(scores, ts, horizon_seconds=3600, timezone_name="UTC")
        self.assertGreaterEqual(tail.gpd_xi, 0.0)
        self.assertLessEqual(tail.gpd_xi, 0.20)
        self.assertIsNotNone(tail.n_eff)
        self.assertIsNotNone(tail.tod_multipliers)
        q50 = predict_tail_quantile(tail, 0.50, local_hour=12)
        q95 = predict_tail_quantile(tail, 0.95, local_hour=12)
        q999 = predict_tail_quantile(tail, 0.999, local_hour=12)
        self.assertLess(q50, q95)
        self.assertLess(q95, q999)
        self.assertGreaterEqual(predict_tail_quantile(tail, 0.999), tail.empirical_q995)
        restored = EvtConformalTail.from_dict(tail.to_dict())
        self.assertEqual(restored, tail)

        uniform = rng.uniform(0.0, 1.0, size=400)
        tail_light = fit_evt_conformal_tail(uniform, _T0 + np.arange(400, dtype=np.int64) * 3600, horizon_seconds=3600)
        self.assertGreaterEqual(tail_light.gpd_xi, 0.0)
        self.assertLessEqual(tail_light.gpd_xi, 0.20)

    def test_cold_start_tail_and_1m_decluster_cap_preserve_clusters(self) -> None:
        tail = cold_start_tail(2.0)
        self.assertGreater(predict_tail_quantile(tail, 0.999), predict_tail_quantile(tail, 0.5))
        fb = fit_evt_conformal_tail(np.array([0.1, 0.2]), np.array([_T0, _T0 + 300], dtype=np.int64), horizon_seconds=3600)
        self.assertEqual(fb.n_samples, 0)

        rng = np.random.default_rng(19)
        ts_1m = _T0 + np.arange(28, dtype=np.int64) * 2 * _DAY
        scores_1m = rng.standard_t(df=3.0, size=28)
        tail_1m = fit_evt_conformal_tail(scores_1m, ts_1m, horizon_seconds=30 * _DAY)
        self.assertGreaterEqual(tail_1m.n_exceedances, 6)
        assert tail_1m.n_eff is not None
        self.assertGreater(tail_1m.n_eff, 10.0)

        ts_dense_1m = _T0 + np.arange(28, dtype=np.int64) * (8 * 3600)
        tail_dense_1m = fit_evt_conformal_tail(scores_1m, ts_dense_1m, horizon_seconds=30 * _DAY)
        assert tail_dense_1m.n_eff is not None
        self.assertGreater(tail_dense_1m.n_eff, 5.0)

    def test_singleton_protection_isolates_heatpump_from_grid_families(self) -> None:
        rng = np.random.default_rng(101)
        hp_ts = _T0 + np.arange(28, dtype=np.int64) * 2 * _DAY
        hp_scores = rng.normal(0.0, 0.8, size=28)

        cal_alone = fit_family_conformal_tails(
            hp_scores, hp_ts, ["heatpump/fleet_total"] * 28, horizon_seconds=3600
        )
        nz_sids: list[str] = []
        nz_scores_parts: list[np.ndarray] = []
        nz_ts_parts: list[np.ndarray] = []
        for idx in range(8):
            nz_sids.extend([f"nz_emi/region/R{idx}"] * 28)
            nz_scores_parts.append(rng.standard_t(df=2.2, size=28) * 5000.0)
            nz_ts_parts.append(hp_ts + idx * 3600)
        all_scores = np.concatenate([hp_scores, *nz_scores_parts])
        all_ts = np.concatenate([hp_ts, *nz_ts_parts])
        all_sids = ["heatpump/fleet_total"] * 28 + nz_sids

        cal_joint = fit_family_conformal_tails(all_scores, all_ts, all_sids, horizon_seconds=3600)
        self.assertEqual(series_family("heatpump/fleet_total"), "heatpump")
        self.assertEqual(cal_joint.series_tails["heatpump/fleet_total"], cal_alone.series_tails["heatpump/fleet_total"])
        self.assertNotIn("heatpump", cal_joint.family_tails)
        self.assertIn("nz_emi", cal_joint.family_tails)

        unseen_nz = select_series_tail(
            "nz_emi/region/Unseen", cal_joint.series_tails, cal_joint.prior_tail, family_tails=cal_joint.family_tails
        )
        self.assertEqual(unseen_nz, cal_joint.family_tails["nz_emi"])
        unseen_other = select_series_tail(
            "ercot/total/TX", cal_joint.series_tails, cal_joint.prior_tail, family_tails=cal_joint.family_tails
        )
        self.assertEqual(unseen_other, cal_joint.prior_tail)

    def test_storm_day_neff_discounting_penalizes_synchronized_family_storms(self) -> None:
        base_scores = np.linspace(-1.0, 0.5, 28, dtype=np.float64)
        base_scores[5] = 4.0
        base_scores[12] = 6.0
        base_scores[20] = 8.0
        sids = [f"nz_emi/region/R{i}" for i in range(8) for _ in range(28)]
        scores = np.tile(base_scores, 8)

        sync_ts = np.concatenate([_T0 + np.arange(28, dtype=np.int64) * 2 * _DAY + i * 1800 for i in range(8)])
        stagger_ts = np.concatenate([_T0 + (np.arange(28, dtype=np.int64) * 20 + i * 2) * _DAY for i in range(8)])

        cal_sync = fit_family_conformal_tails(scores, sync_ts, sids, horizon_seconds=7 * _DAY)
        cal_stag = fit_family_conformal_tails(scores, stagger_ts, sids, horizon_seconds=7 * _DAY)

        fam_sync, fam_stag = cal_sync.family_tails["nz_emi"], cal_stag.family_tails["nz_emi"]
        assert fam_sync.n_eff is not None and fam_stag.n_eff is not None
        self.assertEqual(fam_sync.n_exceedances, 3)
        self.assertEqual(fam_stag.n_exceedances, 24)
        self.assertLess(fam_sync.n_eff, fam_stag.n_eff / 5.0)

        m_sync = cal_sync.series_tails["nz_emi/region/R0"]
        m_stag = cal_stag.series_tails["nz_emi/region/R0"]
        assert m_sync.n_eff is not None and m_stag.n_eff is not None
        self.assertLess(m_sync.n_eff, m_stag.n_eff)
        self.assertGreater(predict_tail_quantile(fam_sync, 0.999), predict_tail_quantile(fam_stag, 0.999))

    def test_tod_gating_and_empirical_q995_floor_gating(self) -> None:
        rng = np.random.default_rng(77)
        ts_dense = _T0 + np.arange(480, dtype=np.int64) * 3600
        hours = ((ts_dense % _DAY) // 3600)
        scales = np.where((hours >= 7) & (hours <= 11), 3.0, 0.6)
        shifted_scores = -2.0 + rng.normal(0.0, scales)

        tail_tod = fit_evt_conformal_tail(shifted_scores, ts_dense, horizon_seconds=3600, timezone_name="UTC")
        self.assertIsNotNone(tail_tod.tod_multipliers)
        q_peak = predict_tail_quantile(tail_tod, 0.999, local_hour=9)
        q_quiet = predict_tail_quantile(tail_tod, 0.999, local_hour=2)
        self.assertGreater(q_peak, q_quiet)

        tail_no_tod = fit_evt_conformal_tail(
            shifted_scores, ts_dense, horizon_seconds=3600, timezone_name="UTC", use_tod_scaling=False
        )
        self.assertIsNone(tail_no_tod.tod_multipliers)

        ts_sparse = _T0 + np.arange(28, dtype=np.int64) * 2 * _DAY
        sparse_scores = rng.normal(0.0, 0.5, size=28)
        sparse_scores[-1] = 25.0
        tail_sparse = fit_evt_conformal_tail(sparse_scores, ts_sparse, horizon_seconds=3600, timezone_name="UTC")
        self.assertIsNone(tail_sparse.tod_multipliers)
        self.assertLess(predict_tail_quantile(tail_sparse, 0.995), tail_sparse.empirical_q995)

        tail_small_v2 = EvtConformalTail(0.90, 1.5, 0.5, 0.08, 0.0, 2.0, 25.0, 1.0, 28, 6, n_eff=28.0)
        tail_dense_v2 = EvtConformalTail(0.90, 1.5, 0.5, 0.08, 0.0, 2.0, 25.0, 1.0, 200, 20, n_eff=200.0)
        tail_legacy_v1 = EvtConformalTail(0.90, 1.5, 0.5, 0.08, 0.0, 2.0, 25.0, 1.0, 28, 6, n_eff=None)
        self.assertLess(predict_tail_quantile(tail_small_v2, 0.999), 25.0)
        self.assertEqual(predict_tail_quantile(tail_dense_v2, 0.999), 25.0)
        self.assertEqual(predict_tail_quantile(tail_legacy_v1, 0.999), 25.0)

    def test_serialization_helpers_and_validation(self) -> None:
        tail = cold_start_tail(1.0, n_eff=12.0)
        restored = deserialize_series_tails(serialize_series_tails({"a/b": tail}))
        self.assertEqual(restored, {"a/b": tail})
        self.assertEqual(deserialize_series_tails(None), {})

        raw_v2 = encode_versioned_json({"x": 1}, "2")
        self.assertEqual(decode_versioned_json(raw_v2, "2", "2", "demo")["x"], 1)
        with self.assertRaises(ValueError):
            decode_versioned_json(raw_v2, "1", "2", "demo")
        with self.assertRaises(ValueError):
            decode_versioned_json(b'{"format_version": "1"}', "2", "2", "demo")
        raw_v1 = json.dumps({"x": 2}).encode("utf-8")
        self.assertEqual(decode_v1_json(raw_v1, "1", "demo")["x"], 2)
        with self.assertRaises(ValueError):
            decode_v1_json(raw_v1, "2", "demo")
        with self.assertRaises(ValueError):
            EvtConformalTail.from_dict({**tail.to_dict(), "n_eff": 0.0})
        with self.assertRaises(ValueError):
            EvtConformalTail.from_dict({**tail.to_dict(), "tod_multipliers": [1.0, 2.0]})


if __name__ == "__main__":
    unittest.main()
