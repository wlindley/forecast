from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import math
import time
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.fixed_dshw import (
    FixedDshwCodec,
    FixedDshwConfig,
    FixedDshwForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
DAY_SEC = 86_400
SLOTS_PER_DAY = DAY_SEC // INTERVAL_SECONDS
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, datetime], float | None],
    *,
    tz_name: str = "UTC",
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF_HP,
    omit_none: bool = False,
) -> ForecastContext:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(ts, datetime.fromtimestamp(ts, tz))
        if val is None:
            if not omit_none:
                pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = entities_fn(ts) if entities_fn is not None else 10
            pts.append(HistoryPoint(ts, float(val), ent))
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    return ForecastContext(ref, as_of, tz_name, SeriesHistory(ref, start_utc, as_of, tuple(pts)))


def _double_seasonal_signal(dt: datetime, *, base: float = 100.0) -> float:
    slot = (dt.hour * 60 + dt.minute) // 5
    dow = dt.weekday()
    daily = 24.0 * math.sin(2.0 * math.pi * slot / SLOTS_PER_DAY) - 8.0 * math.cos(4.0 * math.pi * slot / SLOTS_PER_DAY)
    weekly = (-15.0 if dow >= 5 else 6.0) + 5.0 * math.sin(2.0 * math.pi * (dow * SLOTS_PER_DAY + slot) / (7 * SLOTS_PER_DAY))
    return base + daily + weekly


class FixedDshwCoreSignalTest(unittest.TestCase):
    def test_recovers_double_seasonal_signal_across_horizons(self) -> None:
        n_steps = 28 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda _ts, dt: _double_seasonal_signal(dt))
        model = FixedDshwForecaster(lookback_seconds=28 * DAY_SEC)
        for horizon in (900, 3600, 86_400, 7 * 86_400):
            req = ForecastRequest(origin_utc=as_of, horizon_seconds=horizon, target_quantile=0.5)
            fc = model.predict(ctx, req)
            assert fc is not None
            target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
            expected = _double_seasonal_signal(target_dt)
            self.assertAlmostEqual(fc.predicted_kw, expected, delta=0.5)
            self.assertEqual(fc.model_name, "fixed_dshw")
            self.assertEqual(fc.model_version, "1")

    def test_tracks_level_drift_and_signed_negative_load(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        shift_ts = T0 + 18 * DAY_SEC

        def signed_wave(ts: int, dt: datetime) -> float:
            base = -50.0 + (20.0 if ts >= shift_ts else 0.0)
            return _double_seasonal_signal(dt, base=base)

        ctx = _make_context(T0, n_steps, signed_wave)
        model = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        fc = model.predict(ctx, req)
        assert fc is not None
        target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
        expected = signed_wave(req.target_utc, target_dt)
        self.assertTrue(math.isfinite(fc.predicted_kw))
        self.assertAlmostEqual(fc.predicted_kw, expected, delta=2.0)

    def test_missing_tick_bridging_for_none_and_sparse_gaps(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        def gappy_wave(ts: int, dt: datetime) -> float | None:
            offset_h = (ts - T0) // 3600
            if offset_h in (200, 201, 350) or (as_of - 1800 < ts <= as_of):
                return None
            return _double_seasonal_signal(dt)

        ctx_dense = _make_context(T0, n_steps, gappy_wave, omit_none=False)
        ctx_sparse = _make_context(T0, n_steps, gappy_wave, omit_none=True)
        model = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC, max_staleness_seconds=3600)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        fc_dense = model.predict(ctx_dense, req)
        fc_sparse = model.predict(ctx_sparse, req)
        assert fc_dense is not None and fc_sparse is not None
        self.assertAlmostEqual(fc_dense.predicted_kw, fc_sparse.predicted_kw, places=9)
        target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
        self.assertAlmostEqual(fc_dense.predicted_kw, _double_seasonal_signal(target_dt), delta=1.5)
        self.assertEqual(fc_dense.metadata_dict["staleness_seconds"], "1800")

    def test_dst_spring_forward_and_fall_back_alignment_nz(self) -> None:
        nz = ZoneInfo("Pacific/Auckland")
        transitions = (
            int(datetime(2025, 9, 10, 0, 0, tzinfo=timezone.utc).timestamp()),
            int(datetime(2025, 3, 20, 0, 0, tzinfo=timezone.utc).timestamp()),
        )
        model = FixedDshwForecaster(lookback_seconds=28 * DAY_SEC)
        for start_ts in transitions:
            n_steps = 24 * SLOTS_PER_DAY
            as_of = start_ts + (n_steps - 1) * INTERVAL_SECONDS
            ctx = _make_context(start_ts, n_steps, lambda _ts, dt: _double_seasonal_signal(dt), tz_name="Pacific/Auckland", ref=REF_NZ)
            req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
            fc = model.predict(ctx, req)
            assert fc is not None
            expected = _double_seasonal_signal(datetime.fromtimestamp(req.target_utc, nz))
            self.assertAlmostEqual(fc.predicted_kw, expected, delta=0.5)


class FixedDshwScalingAndAbstentionTest(unittest.TestCase):


if __name__ == "__main__":
    unittest.main()
