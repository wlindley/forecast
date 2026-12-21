from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting.boundaries import ActiveForecasterEntry, IssuedForecastRecord
from forecasting.canonical import CANONICAL_BENCHMARK_TARGETS, CANONICAL_HORIZON_SECONDS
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
        InMemorySeriesData(t.series, "UTC" if t.series.source == "heatpump" else "Pacific/Auckland", ())
        for t in CANONICAL_BENCHMARK_TARGETS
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
        self.assertEqual(len(snap["payload"]["series"]), len(CANONICAL_BENCHMARK_TARGETS))
        self.assertEqual(snap["payload"]["objective"]["ratioLabel"], "999:1")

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
                _HP.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, 0.999,
                active.forecaster_id, active.model_name, active.model_version, hp_pred, origin_utc,
            ))
            nz_actual = 5000.0
            nz_pts.append(HistoryPoint(target_utc, nz_actual, 172))
            records.append(IssuedForecastRecord(
                _NZ.canonical_id, origin_utc, CANONICAL_HORIZON_SECONDS, 0.999,
                active.forecaster_id, active.model_name, active.model_version, nz_actual + 5.0, origin_utc,
            ))

        flog = InMemoryForecastLogStore()
        flog.record_many(records)
        loader = InMemoryContextLoader([
            InMemorySeriesData(_HP, "UTC", tuple(hp_pts)),
            InMemorySeriesData(_NZ, "Pacific/Auckland", tuple(nz_pts)),
        ])

        snap = build_active_model_snapshot(sched, flog, loader, clock, targets=CANONICAL_BENCHMARK_TARGETS[:2])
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
        self.assertEqual(sum(b["exceedanceCount"] for b in hp["hourly30d"]), 300)
        self.assertEqual(sum(b["evaluatedSlots"] for b in hp["hourly30d"]), 350)
        self.assertAlmostEqual(sum(b["shortfallSumKw"] for b in hp["hourly30d"]), sum(1.0 + i * 0.1 for i in range(300)), places=4)
        self.assertEqual([b["bucketStartUtc"] for b in hp["hourly30d"]], sorted(b["bucketStartUtc"] for b in hp["hourly30d"]))
        self.assertEqual({b["forecasterId"] for b in hp["hourly30d"]}, {"persistence@1", "calibrated@2"})
        self.assertEqual(payload["blendedWindows"]["30d"]["exceedanceCount"], 300)

        self.assertEqual(nz["totalExceedances30d"], 0)
        self.assertFalse(nz["exceedancesTruncated"])
        self.assertEqual(nz["exceedances30d"], [])
        self.assertAlmostEqual(nz["windows"]["30d"]["coveragePct"], 100.0, places=6)
        self.assertAlmostEqual(nz["windows"]["1h"]["meanPinballKw"], 0.005, places=6)
        self.assertEqual(nz["latestActualUtc"], _AS_OF)

    def test_validation_rejects_invalid_window_days_and_empty_targets(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_AS_OF, tz=timezone.utc))
        sched, flog, loader = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), _empty_loader()
        with self.assertRaises(ValueError):
            build_active_model_snapshot(sched, flog, loader, clock, window_days=0)
        with self.assertRaises(ValueError):
            build_active_model_snapshot(sched, flog, loader, clock, targets=())

        from forecasting.canonical import HORIZON_1M_SECONDS, HORIZON_1W_SECONDS
        from forecasting.snapshot import active_model_section_id, split_active_model_traces

        sched.append(ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1", horizon_seconds=CANONICAL_HORIZON_SECONDS))
        sched.append(ActiveForecasterEntry(_SAT1, "seasonal_quantile@1", "seasonal_quantile", "1", horizon_seconds=HORIZON_1W_SECONDS))
        sched.append(ActiveForecasterEntry(_SAT1, "seasonal_quantile@1", "seasonal_quantile", "1", horizon_seconds=HORIZON_1M_SECONDS))
        flog.record_many((
            IssuedForecastRecord(_HP.canonical_id, _AS_OF - HORIZON_1W_SECONDS + 3600, HORIZON_1W_SECONDS, 0.999, "seasonal_quantile@1", "seasonal_quantile", "1", 950.0, _AS_OF),
            IssuedForecastRecord(_HP.canonical_id, _AS_OF - HORIZON_1W_SECONDS + 10800, HORIZON_1W_SECONDS, 0.999, "seasonal_quantile@1", "seasonal_quantile", "1", 1020.0, _AS_OF),
        ))
        snap_1w = build_active_model_snapshot(
            sched, flog, loader, clock, horizon_seconds=HORIZON_1W_SECONDS, section_id=active_model_section_id(HORIZON_1W_SECONDS),
        )
        self.assertEqual(snap_1w["sectionId"], "active_model_1w")
        self.assertEqual(snap_1w["payload"]["horizonSlug"], "1w")
        self.assertEqual(snap_1w["payload"]["horizonSeconds"], HORIZON_1W_SECONDS)
        self.assertEqual(snap_1w["payload"]["activeForecaster"]["forecasterId"], "seasonal_quantile@1")
        self.assertIn("30d", snap_1w["payload"]["blendedWindows"])
        hp_1w = next(s for s in snap_1w["payload"]["series"] if s["seriesId"] == _HP.canonical_id)
        self.assertEqual(hp_1w["bucketSeconds"], 7200)
        self.assertEqual(hp_1w["detail24h"], [])
        hp_outlook = hp_1w["forwardOutlook"]
        self.assertEqual(hp_outlook["resolutionSeconds"], 7200)
        self.assertEqual(hp_outlook["slotCount"], 2)
        self.assertEqual(hp_outlook["maxForecastKw"], 1020.0)
        self.assertEqual(len(hp_outlook["buckets"]), 2)
        self.assertEqual(hp_outlook["points"], [])

        snap_1m = build_active_model_snapshot(
            sched, flog, loader, clock, horizon_seconds=HORIZON_1M_SECONDS, section_id=active_model_section_id(HORIZON_1M_SECONDS),
        )
        hp_1m = next(s for s in snap_1m["payload"]["series"] if s["seriesId"] == _HP.canonical_id)
        self.assertEqual(hp_1m["bucketSeconds"], 21600)
        self.assertEqual(hp_1m["detail24h"], [])

        slim, shards = split_active_model_traces(snap_1w)
        self.assertEqual(len(shards), len(CANONICAL_BENCHMARK_TARGETS))
        slim_hp = next(s for s in slim["payload"]["series"] if s["seriesId"] == _HP.canonical_id)
        self.assertTrue(slim_hp["tracePath"].startswith("data/traces/active_model_1w--"))
        self.assertEqual(slim_hp["forwardOutlook"]["buckets"], [])
        shard_name = slim_hp["tracePath"].split("/")[-1]
        self.assertEqual(len(shards[shard_name]["forwardOutlook"]["buckets"]), 2)


if __name__ == "__main__":
    unittest.main()
