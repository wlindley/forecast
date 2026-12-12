"""Boundary tests for `forecasting.baselines.persistence_residual_quantile`."""
from __future__ import annotations

from datetime import datetime, timezone
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import (
    PersistenceResidualQuantileCodec,
    PersistenceResidualQuantileForecaster,
)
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
from forecasting.registry import ForecasterRegistry
from forecasting.scoring import pinball_loss

UTC = timezone.utc
LA = ZoneInfo("America/Los_Angeles")
AKL = ZoneInfo("Pacific/Auckland")
HP_FLEET = SeriesRef("heatpump", "fleet_total")
HP_MEAN = SeriesRef("heatpump", "per_active_mean")
HP_ENTITY = SeriesRef("heatpump", "entity", "HP1")


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0, *, tz: timezone | ZoneInfo = UTC, fold: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=tz, fold=fold).timestamp())


def _ctx(
    ref: SeriesRef,
    tz_name: str,
    points: tuple[HistoryPoint, ...],
    as_of_utc: int,
    start_utc: int | None = None,
) -> ForecastContext:
    lo = start_utc if start_utc is not None else (points[0].timestamp_utc if points else as_of_utc + INTERVAL_SECONDS)
    return ForecastContext(ref, as_of_utc, tz_name, SeriesHistory(ref, lo, as_of_utc, points))


def _build_diurnal_points(
    start_utc: int,
    steps: int,
    tz: ZoneInfo,
    *,
    weekday_surge: float = 40.0,
    weekend_surge: float = 10.0,
    active_fn: tuple[int, int, int] | None = None,
) -> tuple[HistoryPoint, ...]:
    pts: list[HistoryPoint] = []
    for i in range(steps):
        ts = start_utc + i * INTERVAL_SECONDS
        local = datetime.fromtimestamp(ts, tz=tz)
        tod_hr = local.hour + local.minute / 60.0
        surge = weekend_surge if local.weekday() >= 5 else weekday_surge
        # Sharp morning ramp from 06:00 to 08:00 local time.
        ramp = surge * max(0.0, min(1.0, (tod_hr - 6.0) / 2.0)) if tod_hr < 10.0 else surge * max(0.0, 1.0 - (tod_hr - 10.0) / 4.0)
        noise = 0.5 * ((i * 7) % 5 - 2)
        active = 10
        if active_fn is not None:
            cutoff_ts, before_n, after_n = active_fn
            active = before_n if ts < cutoff_ts else after_n
        load = (50.0 + ramp + noise) * (active / 10.0)
        pts.append(HistoryPoint(ts, round(load, 4), active))
    return tuple(pts)


class PersistenceResidualQuantileTest(unittest.TestCase):
    def test_diurnal_ramp_capture_beats_persistence_pinball_and_emits_metadata(self) -> None:
        start = _ts(2025, 11, 1, 0, 0, tz=UTC)
        origin = _ts(2025, 11, 18, 14, 0, tz=UTC)  # Tue 06:00 PST -> ramps to 07:00 PST (+20 kW)
        steps = (origin + 3600 - start) // INTERVAL_SECONDS + 1
        pts = _build_diurnal_points(start, steps, LA, weekday_surge=40.0, weekend_surge=10.0)
        history_pts = tuple(p for p in pts if p.timestamp_utc <= origin)
        actual = next(p.load_kw for p in pts if p.timestamp_utc == origin + 3600)
        assert actual is not None

        prq = PersistenceResidualQuantileForecaster(lookback_seconds=17 * 86_400)
        pers = PersistenceForecaster()
        self.assertIsInstance(prq, Forecaster)
        self.assertEqual(prq.spec.name, "persistence_residual_quantile")
        self.assertEqual(prq.spec.history.lookback_seconds, 17 * 86_400)

        ctx = _ctx(HP_FLEET, "America/Los_Angeles", history_pts, origin)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fc_prq = prq.predict(ctx, req)
        fc_pers = pers.predict(ctx, req)
        assert fc_prq is not None and fc_pers is not None
        self.assertGreater(fc_prq.predicted_kw, fc_pers.predicted_kw + 15.0)
        self.assertLess(
            pinball_loss(fc_prq.predicted_kw, actual, quantile=0.999),
            pinball_loss(fc_pers.predicted_kw, actual, quantile=0.999) * 0.25,
        )

        meta = fc_prq.metadata_dict
        self.assertEqual(meta["pool_kind"], "day_type_tod")
        self.assertEqual(meta["staleness_seconds"], "0")
        self.assertEqual(meta["source_timestamp_utc"], str(origin))
        self.assertGreaterEqual(int(meta["sample_count"]), int(meta["n_eff"]))
        self.assertGreaterEqual(int(meta["n_eff"]), 5)
        self.assertLessEqual(float(meta["q_adjusted"]), 1.0)

    def test_quantile_monotonicity_and_overlap_aware_n_eff(self) -> None:
        # 10 days of UTC data, 13 overlapping 5m slots per day in +-30m around 12:00 UTC.
        start = _ts(2025, 11, 1, 0, 0)
        origin = _ts(2025, 11, 11, 12, 0)
        pts: list[HistoryPoint] = []
        for day in range(10):
            base = start + day * 86_400 + 12 * 3600
            # Include +-30m origins and their +1h endpoints; one day has an outlier spike (+50).
            delta = 50.0 if day == 9 else float(day)
            for off in range(-1800, 1801, INTERVAL_SECONDS):
                pts.append(HistoryPoint(base + off, 100.0, 1))
                pts.append(HistoryPoint(base + off + 3600, 100.0 + delta, 1))
        pts.append(HistoryPoint(origin, 100.0, 1))
        dedup = tuple({p.timestamp_utc: p for p in sorted(pts, key=lambda p: p.timestamp_utc)}.values())
        ctx = _ctx(HP_ENTITY, "UTC", dedup, origin)
        model = PersistenceResidualQuantileForecaster(stratify_day_type=False, tod_window_seconds=1800)

        fc_med = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_hi = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_med is not None and fc_hi is not None
        self.assertGreater(fc_hi.predicted_kw, fc_med.predicted_kw)
        self.assertAlmostEqual(fc_hi.predicted_kw, 150.0, places=5)
        # 10 days * 13 slots = 130 raw samples, but each day's [-30m, +30m] packs at most 2 non-overlapping 1h windows.
        self.assertEqual(int(fc_hi.metadata_dict["sample_count"]), 130)
        self.assertEqual(int(fc_hi.metadata_dict["n_eff"]), 20)
        self.assertEqual(fc_hi.metadata_dict["pool_kind"], "tod")

if __name__ == "__main__":
    unittest.main()
