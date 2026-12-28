from __future__ import annotations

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
    deserialize_series_tails,
    extract_series_grid,
    fit_evt_conformal_tail,
    fit_per_series_tails,
    local_time_features,
    lookup_diurnal_baseline,
    make_time_blocked_folds,
    predict_tail_quantile,
    select_series_tail,
    serialize_series_tails,
)

_T0 = 1_764_547_200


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
        grid = extract_series_grid(ctx, 5 * 86_400, normalize_by_active_entities=False)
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
        ds = build_direct_dataset((ctx1, ctx2), horizon_seconds=3600, lookback_seconds=4 * 86_400, stride_seconds=3600)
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

    def test_evt_conformal_tail_fit_predict_and_json_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        scores = rng.standard_t(df=4.0, size=600)
        ts = _T0 + np.arange(600, dtype=np.int64) * 3600
        tail = fit_evt_conformal_tail(scores, ts, cluster_gap_seconds=3600)
        q50 = predict_tail_quantile(tail, 0.50)
        q95 = predict_tail_quantile(tail, 0.95)
        q999 = predict_tail_quantile(tail, 0.999)
        self.assertLess(q50, q95)
        self.assertLess(q95, q999)
        self.assertGreaterEqual(q999, tail.empirical_q995)
        restored = EvtConformalTail.from_dict(tail.to_dict())
        self.assertEqual(restored, tail)

    def test_cold_start_tail_handles_short_history(self) -> None:
        tail = cold_start_tail(2.0)
        self.assertGreater(predict_tail_quantile(tail, 0.999), predict_tail_quantile(tail, 0.5))
        fb = fit_evt_conformal_tail(np.array([0.1, 0.2]), np.array([_T0, _T0 + 300], dtype=np.int64), cluster_gap_seconds=3600)
        self.assertEqual(fb.n_samples, 0)

    def test_per_series_tails_fit_select_and_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        smooth = rng.normal(0.0, 0.5, size=200)
        spiky = rng.standard_t(df=3.0, size=200) * 3.0
        scores = np.concatenate((smooth, spiky))
        ts = _T0 + np.arange(400, dtype=np.int64) * 3600
        sids = ["nz_emi/total/NZ"] * 200 + ["heatpump/fleet_total"] * 200
        g_tail, s_tails = fit_per_series_tails(scores, ts, sids, cluster_gap_seconds=3600)
        q_smooth = predict_tail_quantile(select_series_tail("nz_emi/total/NZ", s_tails, g_tail), 0.999)
        q_spiky = predict_tail_quantile(select_series_tail("heatpump/fleet_total", s_tails, g_tail), 0.999)
        self.assertLess(q_smooth, q_spiky)
        self.assertEqual(select_series_tail("unseen/series", s_tails, g_tail), g_tail)
        restored = deserialize_series_tails(serialize_series_tails(s_tails))
        self.assertEqual(restored, s_tails)
        self.assertEqual(deserialize_series_tails(None), {})


if __name__ == "__main__":
    unittest.main()
