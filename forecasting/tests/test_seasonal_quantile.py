"""Boundary tests for `forecasting.baselines.seasonal_quantile`."""
from __future__ import annotations

from datetime import datetime, timezone
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster
from forecasting.baselines.seasonal_quantile import (
    SEASONAL_QUANTILE_MODEL_NAME,
    SEASONAL_QUANTILE_MODEL_VERSION,
    SeasonalQuantileForecaster,
)
from forecasting.models import (
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)

DAY_SECONDS = 86_400
# 2025-12-08T00:00:00Z is Monday (weekday); 2025-12-06T00:00:00Z is Saturday (weekend).
MON_UTC = int(datetime(2025, 12, 8, 12, 0, tzinfo=timezone.utc).timestamp())
SAT_UTC = int(datetime(2025, 12, 6, 12, 0, tzinfo=timezone.utc).timestamp())
HP_REF = SeriesRef("heatpump", "fleet_total")
NZ_REF = SeriesRef("nz_emi", "total", "NZ")


def _make_context(
    ref: SeriesRef,
    as_of_utc: int,
    tz_name: str,
    points: tuple[HistoryPoint, ...],
) -> ForecastContext:
    start_utc = points[0].timestamp_utc if points else as_of_utc + INTERVAL_SECONDS
    return ForecastContext(ref, as_of_utc, tz_name, SeriesHistory(ref, start_utc, as_of_utc, points))


def _dense_points(
    start_utc: int,
    end_utc: int,
    *,
    tz_name: str = "UTC",
    weekday_load: float = 100.0,
    weekend_load: float = 200.0,
    active_entities: int = 10,
) -> tuple[HistoryPoint, ...]:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for ts in range(start_utc, end_utc + INTERVAL_SECONDS, INTERVAL_SECONDS):
        local = datetime.fromtimestamp(ts, tz=tz)
        load = weekend_load if local.weekday() >= 5 else weekday_load
        pts.append(HistoryPoint(ts, load, active_entities))
    return tuple(pts)


class SeasonalQuantileForecasterTest(unittest.TestCase):
    def test_weekday_weekend_stratification_and_metadata(self) -> None:
        model = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=4,
            normalize_by_active_entities=False,
        )
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, SEASONAL_QUANTILE_MODEL_NAME)
        self.assertEqual(model.spec.version, SEASONAL_QUANTILE_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, 14 * DAY_SECONDS + INTERVAL_SECONDS)

        # Build sparse points at 13:00 UTC across 14 days prior to Monday 12:00 UTC (10 weekdays, 4 weekends).
        origin = MON_UTC
        target_ts = origin + 3600  # Monday 13:00 UTC
        pts = tuple(
            HistoryPoint(target_ts - d * DAY_SECONDS, 250.0 if datetime.fromtimestamp(target_ts - d * DAY_SECONDS, tz=timezone.utc).weekday() >= 5 else 100.0 + d, 10)
            for d in range(14, 0, -1)
        )
        ctx = _make_context(HP_REF, origin, "UTC", pts)
        fc_wd = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_wd is not None
        self.assertEqual(fc_wd.predicted_kw, 114.0)
        self.assertEqual(fc_wd.metadata_dict["day_type"], "weekday")
        self.assertEqual(fc_wd.metadata_dict["used_fallback"], "false")
        self.assertEqual(fc_wd.metadata_dict["pool_size"], "10")
        self.assertEqual(fc_wd.metadata_dict["scale_active_entities"], "none")

        # Same history queried for Saturday 13:00 UTC selects only the 2 prior weekend samples (250.0).
        sat_origin = SAT_UTC
        sat_pts = tuple(p for p in pts if p.timestamp_utc <= sat_origin)
        sat_ctx = _make_context(HP_REF, sat_origin, "UTC", sat_pts)
        model_wknd = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=2,
            normalize_by_active_entities=False,
        )
        fc_we = model_wknd.predict(sat_ctx, ForecastRequest(origin_utc=sat_origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_we is not None
        self.assertEqual(fc_we.predicted_kw, 250.0)
        self.assertEqual(fc_we.metadata_dict["day_type"], "weekend")
        self.assertEqual(fc_we.metadata_dict["used_fallback"], "false")
        self.assertEqual(fc_we.metadata_dict["pool_size"], "2")

    def test_fallback_to_all_day_types_missingness_and_abstention(self) -> None:
        origin = SAT_UTC  # target = Saturday 13:00 UTC
        target_ts = origin + 3600
        # 5 weekdays (100.0) + 2 weekend points (300.0) + 1 missing weekend point
        pts_list: list[HistoryPoint] = []
        for d in range(8, 0, -1):
            ts = target_ts - d * DAY_SECONDS
            is_we = datetime.fromtimestamp(ts, tz=timezone.utc).weekday() >= 5
            if d == 7:
                pts_list.append(HistoryPoint(ts, None, 0))
            else:
                pts_list.append(HistoryPoint(ts, 300.0 if is_we else 100.0, 5))
        ctx = _make_context(HP_REF, origin, "UTC", tuple(pts_list))

        # min_samples=4 -> only 1 valid weekend point (< 4), falls back to all 7 valid points!
        model = SeasonalQuantileForecaster(
            lookback_seconds=10 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=4,
            normalize_by_active_entities=False,
        )
        fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, 300.0)
        self.assertEqual(fc.metadata_dict["used_fallback"], "true")
        self.assertEqual(fc.metadata_dict["pool_size"], "7")

        # min_samples=8 -> even combined pool (7) is too small -> abstains (None).
        strict = SeasonalQuantileForecaster(
            lookback_seconds=10 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=8,
        )
        self.assertIsNone(strict.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600)))

        # Empty, out-of-lookback, and all-missing contexts abstain cleanly.
        empty_ctx = _make_context(HP_REF, origin, "UTC", ())
        all_missing_ctx = _make_context(HP_REF, origin, "UTC", (HistoryPoint(origin, None, 0),))
        too_old_ctx = _make_context(HP_REF, origin, "UTC", (HistoryPoint(origin - 10 * DAY_SECONDS - 300, 50.0, 1),))
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=origin)))
        self.assertIsNone(model.predict(all_missing_ctx, ForecastRequest(origin_utc=origin)))
        self.assertIsNone(model.predict(too_old_ctx, ForecastRequest(origin_utc=origin)))

    def test_midnight_wraparound_slot_window(self) -> None:
        # Target = 2025-12-09T00:00:00Z (slot 0); slot_window=1 matches slots 287 (23:55), 0 (00:00), 1 (00:05).
        origin = int(datetime(2025, 12, 8, 23, 0, tzinfo=timezone.utc).timestamp())
        pts: list[HistoryPoint] = []
        for d in range(4, 0, -1):
            base = int(datetime(2025, 12, 9 - d, 0, 0, tzinfo=timezone.utc).timestamp())
            pts.append(HistoryPoint(base - INTERVAL_SECONDS, 80.0, 2))   # 23:55 prev day (slot 287)
            pts.append(HistoryPoint(base, 90.0, 2))                      # 00:00 (slot 0)
            pts.append(HistoryPoint(base + INTERVAL_SECONDS, 100.0, 2))  # 00:05 (slot 1)
            pts.append(HistoryPoint(base + 2 * INTERVAL_SECONDS, 999.0, 2))  # 00:10 (slot 2 - excluded)
        pts.sort(key=lambda p: p.timestamp_utc)
        ctx = _make_context(HP_REF, origin, "UTC", tuple(pts))
        model = SeasonalQuantileForecaster(
            lookback_seconds=7 * DAY_SECONDS, slot_window=1, half_life_days=None, min_samples=6,
            normalize_by_active_entities=False,
        )
        fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, 100.0)
        self.assertEqual(fc.metadata_dict["target_slot"], "0")



if __name__ == "__main__":
    unittest.main()
