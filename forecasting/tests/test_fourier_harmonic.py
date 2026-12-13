from __future__ import annotations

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
from forecasting.baselines.fourier_harmonic import (
    FourierHarmonicCodec,
    FourierHarmonicConfig,
    FourierHarmonicForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
NZ_SERIES = SeriesRef("nz_emi", "total", "NZ")
HP_SERIES = SeriesRef("heatpump", "fleet_total")
SLOTS_PER_DAY = 288
SLOTS_PER_WEEK = 2016


def _harmonic_signal(step: int) -> float:
    diurnal = (
        25.0 * math.sin(2.0 * math.pi * step / SLOTS_PER_DAY + 0.3)
        + 10.0 * math.cos(2.0 * math.pi * 2 * step / SLOTS_PER_DAY - 0.5)
        + 4.0 * math.sin(2.0 * math.pi * 5 * step / SLOTS_PER_DAY + 1.1)
        + 2.0 * math.cos(2.0 * math.pi * 8 * step / SLOTS_PER_DAY)
    )
    weekly = (
        14.0 * math.sin(2.0 * math.pi * step / SLOTS_PER_WEEK - 0.2)
        + 6.0 * math.cos(2.0 * math.pi * 2 * step / SLOTS_PER_WEEK + 0.7)
        + 3.0 * math.sin(2.0 * math.pi * 4 * step / SLOTS_PER_WEEK)
    )
    return 500.0 + diurnal + weekly


def _local_diurnal(ts: int, tz: ZoneInfo) -> float:
    dt = datetime.fromtimestamp(ts, tz=tz)
    tod = (dt.hour * 3600 + dt.minute * 60 + dt.second) / 86_400.0
    return 100.0 + 30.0 * math.sin(2.0 * math.pi * tod) + 10.0 * math.cos(4.0 * math.pi * tod)


def _make_context(
    points: tuple[HistoryPoint, ...],
    *,
    start_utc: int,
    as_of_utc: int,
    target_as_of_utc: int | None = None,
    tz: str = "UTC",
    series: SeriesRef = NZ_SERIES,
) -> ForecastContext:
    hist_end = as_of_utc if target_as_of_utc is None else target_as_of_utc
    return ForecastContext(series, as_of_utc, tz, SeriesHistory(series, start_utc, hist_end, points))


class FourierHarmonicCoreTest(unittest.TestCase):
    def test_exact_sinusoid_and_multi_harmonic_recovery(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(n_steps))
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin)
        model = FourierHarmonicForecaster()
        self.assertIsInstance(model, Forecaster)

        for horizon in (3600, 21_600, 86_400, 604_800):
            for q in (0.5, 0.999):
                with self.subTest(horizon=horizon, q=q):
                    fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=horizon, target_quantile=q))
                    assert fc is not None
                    expected = _harmonic_signal(n_steps - 1 + horizon // INTERVAL_SECONDS)
                    self.assertAlmostEqual(fc.predicted_kw, expected, places=5)
                    self.assertEqual(fc.metadata_dict["weeks_used"], "4")
                    self.assertAlmostEqual(float(fc.metadata_dict["residual_quantile_kw"]), 0.0, places=5)

        short_n = 2 * SLOTS_PER_WEEK
        short_origin = T0 + (short_n - 1) * INTERVAL_SECONDS
        short_ctx = _make_context(pts[:short_n], start_utc=T0, as_of_utc=short_origin)
        fc_short = model.predict(short_ctx, ForecastRequest(origin_utc=short_origin, horizon_seconds=3600))
        assert fc_short is not None
        self.assertEqual(fc_short.metadata_dict["weeks_used"], "2")
        self.assertAlmostEqual(fc_short.predicted_kw, _harmonic_signal(short_n - 1 + 12), places=5)

    def test_ar1_decay_projects_remainder_across_horizons(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        bump = 40.0
        pts = tuple(
            HistoryPoint(
                T0 + i * INTERVAL_SECONDS,
                _harmonic_signal(i) + (bump if i == n_steps - 1 else 0.0),
                1,
            )
            for i in range(n_steps)
        )
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin)
        model_ar = FourierHarmonicForecaster(phi=0.92)
        model_zero = FourierHarmonicForecaster(phi=0.0)

        fc_5m = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=300, target_quantile=0.5))
        fc_1h = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_24h = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=86_400, target_quantile=0.5))
        fc_zero = model_zero.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_5m is not None and fc_1h is not None and fc_24h is not None and fc_zero is not None

        ar_5m = float(fc_5m.metadata_dict["ar1_component_kw"])
        ar_1h = float(fc_1h.metadata_dict["ar1_component_kw"])
        ar_24h = float(fc_24h.metadata_dict["ar1_component_kw"])
        self.assertAlmostEqual(float(fc_zero.metadata_dict["ar1_component_kw"]), 0.0, places=6)
        self.assertGreater(ar_5m, ar_1h)
        self.assertGreater(ar_1h, ar_24h)
        self.assertAlmostEqual(ar_1h / ar_5m, 0.92 ** 11, places=4)
        self.assertLess(abs(ar_24h), 1e-6)

    def test_gap_interpolation_and_abstention_conditions(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        gap_indices = set(range(500, 506)) | set(range(2000, 2008)) | set(range(6000, 6004))
        gapped_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i in gap_indices else _harmonic_signal(i), 0 if i in gap_indices else 1)
            for i in range(n_steps)
        )
        model = FourierHarmonicForecaster()
        fc_gap = model.predict(
            _make_context(gapped_pts, start_utc=T0, as_of_utc=origin),
            ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5),
        )
        assert fc_gap is not None
        expected = _harmonic_signal(n_steps - 1 + 12)
        self.assertLess(abs(fc_gap.predicted_kw - expected), 1.5)
        self.assertGreater(float(fc_gap.metadata_dict["missing_fraction"]), 0.0)

        sparse_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1)
            for i in range(n_steps)
            if i not in gap_indices
        )
        fc_sparse = model.predict(
            _make_context(sparse_pts, start_utc=T0, as_of_utc=origin),
            ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5),
        )
        assert fc_sparse is not None
        self.assertAlmostEqual(fc_sparse.predicted_kw, fc_gap.predicted_kw, places=6)

        too_missing = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i % 5 == 0 else _harmonic_signal(i), 0 if i % 5 == 0 else 1)
            for i in range(n_steps)
        )
        self.assertIsNone(
            model.predict(_make_context(too_missing, start_utc=T0, as_of_utc=origin), ForecastRequest(origin_utc=origin))
        )

        stale_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i >= n_steps - 13 else _harmonic_signal(i), 0 if i >= n_steps - 13 else 1)
            for i in range(n_steps)
        )
        self.assertIsNone(
            model.predict(_make_context(stale_pts, start_utc=T0, as_of_utc=origin), ForecastRequest(origin_utc=origin))
        )

        within_stale_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1)
            for i in range(n_steps - 3)
        )
        fc_lag = model.predict(
            _make_context(
                within_stale_pts,
                start_utc=T0,
                as_of_utc=origin,
                target_as_of_utc=origin - 3 * INTERVAL_SECONDS,
            ),
