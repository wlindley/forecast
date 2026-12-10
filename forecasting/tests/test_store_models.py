"""Boundary unit tests for `forecasting.boundaries.stores`."""
from __future__ import annotations

import math
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from forecasting.boundaries import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ForecastLogStore,
    IssuedForecastRecord,
    validate_forecaster_id,
)
from forecasting.canonical import ScheduleRuleError

_PT = ZoneInfo("America/Los_Angeles")
_SAT_UTC = int(datetime(2026, 12, 5, 0, 0, tzinfo=_PT).timestamp())
_MON_UTC = int(datetime(2026, 12, 7, 0, 0, tzinfo=_PT).timestamp())


class ForecasterIdValidationTest(unittest.TestCase):
    def test_valid_and_invalid_forecaster_ids(self) -> None:
        for good in ("persistence@1", "lgbm_v2@2026.12-rc1", "a", "0" * 128):
            self.assertEqual(validate_forecaster_id(good), good)
        for bad in ("", " ", ".lead", "../escape", "a/b", "a\\b", "a..b", "a b", "0" * 129, 123):
            with self.assertRaises(ValueError, msg=f"expected failure for {bad!r}"):
                validate_forecaster_id(bad)


class ActiveForecasterEntryTest(unittest.TestCase):
    def test_valid_entry_params_sorting_properties_and_roundtrip(self) -> None:
        entry = ActiveForecasterEntry(
            effective_from_utc=_SAT_UTC,
            forecaster_id="persistence@1",
            model_name="persistence",
            model_version="1",
            params=(("z_flag", True), ("alpha", 0.5), ("max_staleness_seconds", 3600), ("mode", "fast")),
            artifact_id="art-001",
            recorded_at_utc=_SAT_UTC + 60,
            reason="  Initial baseline  ",
        )
        self.assertEqual(
            entry.params,
            (("alpha", 0.5), ("max_staleness_seconds", 3600), ("mode", "fast"), ("z_flag", True)),
        )
        self.assertEqual(entry.params_dict["max_staleness_seconds"], 3600)
        self.assertEqual(entry.reason, "Initial baseline")
        self.assertEqual(entry.effective_from_pacific, "2026-12-05T00:00:00-08:00")

        payload = entry.to_dict()
        self.assertEqual(payload["effective_from_pacific"], "2026-12-05T00:00:00-08:00")
        restored = ActiveForecasterEntry.from_dict(payload)
        self.assertEqual(restored, entry)

    def test_rejects_weekday_bad_params_and_invalid_fields(self) -> None:
        with self.assertRaises(ScheduleRuleError):
            ActiveForecasterEntry(_MON_UTC, "persistence@1", "persistence", "1")
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC + 1, "persistence@1", "persistence", "1")
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", params=(("k", math.nan),))
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", params=(("k", 1), ("k", 2)))
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", params=(("k", [1]),))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", artifact_id="../bad")
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", reason="x" * 241)
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", reason=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", params=[("k", 1)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ActiveForecasterEntry(_SAT_UTC, "persistence@1", "persistence", "1", params=(("k",),))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ActiveForecasterEntry.from_dict("not-a-mapping")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ActiveForecasterEntry.from_dict({"effective_from_utc": _SAT_UTC, "params": ["not-dict"]})
        with self.assertRaises(ValueError):
            ActiveForecasterEntry.from_dict({"effective_from_utc": _SAT_UTC})


class IssuedForecastRecordAndAbcsTest(unittest.TestCase):
    def test_issued_forecast_record_valid_abstention_and_rejections(self) -> None:
        rec = IssuedForecastRecord(
            series_id="heatpump/fleet_total",
            origin_utc=_SAT_UTC,
            horizon_seconds=3600,
            target_quantile=0.999,
            forecaster_id="persistence@1",
            model_name="persistence",
            model_version="1",
            predicted_kw=123,
            issued_at_utc=_SAT_UTC + 5,
        )
        self.assertEqual(rec.target_utc, _SAT_UTC + 3600)
        self.assertFalse(rec.abstained)
        self.assertIs(type(rec.predicted_kw), float)

        abstained = IssuedForecastRecord(
            series_id="nz_emi/total/NZ",
            origin_utc=_SAT_UTC,
            horizon_seconds=3600,
            target_quantile=0.999,
            forecaster_id="persistence@1",
            model_name="persistence",
            model_version="1",
            predicted_kw=None,
            issued_at_utc=_SAT_UTC + 5,
            is_backfill=True,
        )
        self.assertTrue(abstained.abstained)

        neg_rec = IssuedForecastRecord(
            "nz_emi/total/NZ", _SAT_UTC, 3600, 0.999, "persistence@1", "persistence", "1", -12.5, 0
        )
        self.assertEqual(neg_rec.predicted_kw, -12.5)
        with self.assertRaises(ValueError):
            IssuedForecastRecord("s", _SAT_UTC + 1, 3600, 0.999, "persistence@1", "persistence", "1", 1.0, 0)
        with self.assertRaises(ValueError):
            IssuedForecastRecord(" ", _SAT_UTC, 3600, 0.999, "persistence@1", "persistence", "1", 1.0, 0)
        with self.assertRaises(ValueError):
            IssuedForecastRecord("s", _SAT_UTC, 0, 0.999, "persistence@1", "persistence", "1", 1.0, 0)
        with self.assertRaises(ValueError):
            IssuedForecastRecord("s", _SAT_UTC, 3600, 1.0, "persistence@1", "persistence", "1", 1.0, 0)
        with self.assertRaises(ValueError):
            IssuedForecastRecord("s", _SAT_UTC, 3600, 0.999, "persistence@1", "persistence", "1", math.inf, 0)
        with self.assertRaises(ValueError):
            IssuedForecastRecord("s", _SAT_UTC, 3600, 0.999, "persistence@1", "persistence", "1", 1.0, 0, is_backfill=1)  # type: ignore[arg-type]

    def test_store_abcs_cannot_be_instantiated_directly(self) -> None:
        with self.assertRaises(TypeError):
            ForecasterScheduleStore()  # type: ignore[abstract]
        with self.assertRaises(TypeError):
            ForecastLogStore()  # type: ignore[abstract]


if __name__ == "__main__":
    unittest.main()
