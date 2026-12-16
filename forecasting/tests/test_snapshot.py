from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting.boundaries import ActiveForecasterEntry, IssuedForecastRecord
from forecasting.canonical import CANONICAL_HORIZON_SECONDS
from forecasting.forecast_log import InMemoryForecastLogStore
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import HistoryPoint, SeriesRef
from forecasting.schedule_store import InMemoryForecasterScheduleStore
from forecasting.snapshot import (
    ACTIVE_MODEL_FRESHNESS_SECONDS,
    ACTIVE_MODEL_SECTION_ID,
    MAX_EXCEEDANCE_MARKERS,
    build_active_model_snapshot,
)
from status_page.models import SectionSnapshot, SectionStatus

_PT = ZoneInfo("America/Los_Angeles")
_SAT1 = int(datetime(2026, 11, 7, 0, 0, tzinfo=_PT).timestamp())
_SAT2 = int(datetime(2026, 12, 5, 0, 0, tzinfo=_PT).timestamp())
_AS_OF = int(datetime(2026, 12, 5, 18, 0, tzinfo=_PT).timestamp())
_HP = SeriesRef("heatpump", "fleet_total")
_NZ = SeriesRef("nz_emi", "total", key="NZ")


def _empty_loader() -> InMemoryContextLoader:
    return InMemoryContextLoader([
        InMemorySeriesData(_HP, "UTC", ()),
        InMemorySeriesData(_NZ, "Pacific/Auckland", ()),
    ])


class ActiveModelSnapshotTest(unittest.TestCase):
    def test_empty_schedule_emits_pending_section_snapshot(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF + 45, tz=timezone.utc))
        snap = build_active_model_snapshot(
            InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), _empty_loader(), clock
        )
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap)))
        self.assertEqual(parsed.section_id, ACTIVE_MODEL_SECTION_ID)
        self.assertEqual(parsed.status, SectionStatus.PENDING)
        self.assertEqual(parsed.freshness_max_age_seconds, ACTIVE_MODEL_FRESHNESS_SECONDS)
        self.assertEqual(parsed.history, ())
        self.assertIsNone(snap["payload"]["activeForecaster"])
        self.assertEqual(snap["payload"]["timeline"], [])
        self.assertEqual(len(snap["payload"]["series"]), 2)
        self.assertEqual(snap["payload"]["objective"]["ratioLabel"], "99:1")

    def test_multi_forecaster_30d_snapshot_metrics_envelopes_truncation_and_contract(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF + 120, tz=timezone.utc))
        sched = InMemoryForecasterScheduleStore()
        e1 = ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1", recorded_at_utc=_SAT1, reason="Init")
        e2 = ActiveForecasterEntry(_SAT2, "calibrated@2", "calibrated", "2", recorded_at_utc=_SAT2, reason="Promote")
        sched.append(e1)
        sched.append(e2)

        num_slots = 400
        start_target = _AS_OF - (num_slots - 1) * INTERVAL_SECONDS
        hp_pts: list[HistoryPoint] = []
        nz_pts: list[HistoryPoint] = []
        records: list[IssuedForecastRecord] = []
        for idx in range(num_slots):
            target_utc = start_target + idx * INTERVAL_SECONDS
            origin_utc = target_utc - CANONICAL_HORIZON_SECONDS
            active = e2 if origin_utc >= _SAT2 else e1
            hp_actual = 800.0 + idx * 0.5
            hp_pts.append(HistoryPoint(target_utc, hp_actual, 700))
            if idx < 300:
                hp_pred: float | None = hp_actual - (1.0 + idx * 0.1)
            elif idx < 350:
                hp_pred = hp_actual + 10.0
            else:
                hp_pred = None
            records.append(IssuedForecastRecord(
                _HP.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, 0.99,
                active.forecaster_id, active.model_name, active.model_version, hp_pred, origin_utc,
            ))
            nz_actual = 5000.0
            nz_pts.append(HistoryPoint(target_utc, nz_actual, 172))
            records.append(IssuedForecastRecord(
                _NZ.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, 0.99,
                active.forecaster_id, active.model_name, active.model_version, nz_actual + 5.0, origin_utc,
            ))

        flog = InMemoryForecastLogStore()
        flog.record_many(records)
        loader = InMemoryContextLoader([
            InMemorySeriesData(_HP, "UTC", tuple(hp_pts)),
            InMemorySeriesData(_NZ, "Pacific/Auckland", tuple(nz_pts)),
        ])

        snap = build_active_model_snapshot(sched, flog, loader, clock)
        parsed = SectionSnapshot.from_dict(json.loads(json.dumps(snap)))
        self.assertEqual(parsed.status, SectionStatus.OK)
        self.assertEqual(len(parsed.history), 1)
        self.assertEqual(parsed.history[0].point_id, "2026-12-05-active_model")

        payload = snap["payload"]
        self.assertEqual(payload["timezone"], "America/Los_Angeles")
        self.assertEqual(payload["asOfUtc"], _AS_OF)
        self.assertEqual(payload["activeForecaster"]["forecasterId"], "calibrated@2")
        self.assertEqual([t["forecasterId"] for t in payload["timeline"]], ["persistence@1", "calibrated@2"])

        by_id = {s["seriesId"]: s for s in payload["series"]}
        hp = by_id[_HP.canonical_id]
        nz = by_id[_NZ.canonical_id]

        w30 = hp["windows"]["30d"]
        self.assertEqual((w30["scoredSlots"], w30["evaluatedSlots"], w30["abstainedSlots"]), (400, 350, 50))
        self.assertEqual((w30["coveredSlots"], w30["exceedanceCount"]), (50, 300))
        self.assertAlmostEqual(w30["coveragePct"], 50 / 400 * 100.0, places=6)
        self.assertAlmostEqual(w30["abstentionRatePct"], 50 / 400 * 100.0, places=6)
        self.assertAlmostEqual(w30["maxShortfallKw"], 1.0 + 299 * 0.1, places=6)
        self.assertEqual(hp["totalExceedances30d"], 300)
        self.assertTrue(hp["exceedancesTruncated"])
        self.assertEqual(len(hp["exceedances30d"]), MAX_EXCEEDANCE_MARKERS)
        exc_ts = [e["tsUtc"] for e in hp["exceedances30d"]]
        self.assertEqual(exc_ts, sorted(exc_ts))
        self.assertAlmostEqual(min(e["shortfallKw"] for e in hp["exceedances30d"]), 6.0, places=6)

        self.assertEqual(len(hp["detail24h"]), 288)
        self.assertTrue(all(b["slotCount"] <= 12 for b in hp["hourly30d"]))
        self.assertEqual([b["bucketStartUtc"] for b in hp["hourly30d"]], sorted(b["bucketStartUtc"] for b in hp["hourly30d"]))
        self.assertEqual({b["forecasterId"] for b in hp["hourly30d"]}, {"persistence@1", "calibrated@2"})

        self.assertEqual(nz["totalExceedances30d"], 0)
        self.assertFalse(nz["exceedancesTruncated"])
        self.assertEqual(nz["exceedances30d"], [])
        self.assertAlmostEqual(nz["windows"]["30d"]["coveragePct"], 100.0, places=6)
        self.assertAlmostEqual(nz["windows"]["1h"]["meanPinballKw"], 0.05, places=6)
        self.assertEqual(nz["latestActualUtc"], _AS_OF)

    def test_quantile_cutover_preserves_history_and_emits_objective_transitions(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF + 30, tz=timezone.utc))
        sched = InMemoryForecasterScheduleStore()
        e1 = ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1", recorded_at_utc=_SAT1, reason="Init")
        sched.append(e1)
        start_target = _AS_OF - 11 * INTERVAL_SECONDS
        hp_pts, nz_pts, records = [], [], []
        for idx in range(12):
            target_utc = start_target + idx * INTERVAL_SECONDS
            origin_utc = target_utc - CANONICAL_HORIZON_SECONDS
            q = 0.999 if idx < 6 else 0.99
            hp_pts.append(HistoryPoint(target_utc, 100.0, 10))
            nz_pts.append(HistoryPoint(target_utc, 1000.0, 10))
            records.append(IssuedForecastRecord(_HP.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, q, e1.forecaster_id, e1.model_name, e1.model_version, 110.0, origin_utc))
            records.append(IssuedForecastRecord(_NZ.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, q, e1.forecaster_id, e1.model_name, e1.model_version, 1010.0, origin_utc))
        flog = InMemoryForecastLogStore()
        flog.record_many(records)
        loader = InMemoryContextLoader([InMemorySeriesData(_HP, "UTC", tuple(hp_pts)), InMemorySeriesData(_NZ, "Pacific/Auckland", tuple(nz_pts))])
        snap = build_active_model_snapshot(sched, flog, loader, clock)
        payload = snap["payload"]
        cutover_ts = start_target + 6 * INTERVAL_SECONDS
        self.assertEqual(payload["objectiveTransitions"], [{"tsUtc": cutover_ts, "fromQuantile": 0.999, "toQuantile": 0.99, "fromRatioLabel": "999:1", "toRatioLabel": "99:1"}])
        self.assertEqual(snap["history"][0]["metrics"]["targetQuantile"], 0.99)
        hp = next(s for s in payload["series"] if s["seriesId"] == _HP.canonical_id)
        w1h = hp["windows"]["1h"]
        self.assertEqual((w1h["evaluatedSlots"], w1h["abstainedSlots"], w1h["coveredSlots"]), (12, 0, 12))
        self.assertAlmostEqual(w1h["meanPinballKw"], (6 * 0.01 + 6 * 0.1) / 12.0, places=9)
        self.assertEqual([p["targetQuantile"] for p in hp["detail24h"]], [0.999] * 6 + [0.99] * 6)

    def test_validation_rejects_invalid_window_days_and_empty_targets(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        sched, flog, loader = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), _empty_loader()
        with self.assertRaises(ValueError):
            build_active_model_snapshot(sched, flog, loader, clock, window_days=0)
        with self.assertRaises(ValueError):
            build_active_model_snapshot(sched, flog, loader, clock, targets=())


if __name__ == "__main__":
    unittest.main()
