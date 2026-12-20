from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_common.testing import FakeClock
from forecast_data.analytics import AnalyticsService
from forecast_data.granularity_snapshot import (
    GRANULARITY_CATEGORY,
    GRANULARITY_SECTION_ID,
    build_granularity_snapshot,
    public_levels_for_source,
)
from forecast_data.granularity_traces import query_level_hourly_traces
from forecast_data.models import Entity, HierarchyEntry, Observation, Quality, SourceSpec, to_epoch_utc
from forecast_data.sources.heatpump import HEATPUMP_SPEC
from forecast_data.sources.nz_emi import NZ_EMI_SPEC
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


class GranularitySnapshotTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name) / "data")
        self.clock = FakeClock(datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc))
        self.analytics = AnalyticsService(self.store, self.clock, (NZ_EMI_SPEC, HEATPUMP_SPEC))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_privacy_spec_flags_and_entity_guard(self) -> None:
        self.assertFalse(HEATPUMP_SPEC.allow_public_entity_ids)
        self.assertTrue(NZ_EMI_SPEC.allow_public_entity_ids)
        self.assertEqual(public_levels_for_source(HEATPUMP_SPEC), ("fleet_total", "per_active_mean"))
        self.assertEqual(public_levels_for_source(NZ_EMI_SPEC), ("total", "island", "region", "network", "entity"))
        with self.assertRaises(ValueError):
            SourceSpec("bad", "Bad", "UTC", date(2026, 1, 1), allow_public_entity_ids="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            query_level_hourly_traces(self.store, HEATPUMP_SPEC, ("entity",), T0, T0 + 3600)

    def test_empty_store_returns_pending_snapshot(self) -> None:
        snap = build_granularity_snapshot(self.analytics, self.clock)
        self.assertEqual((snap["sectionId"], snap["category"], snap["status"]), (GRANULARITY_SECTION_ID, GRANULARITY_CATEGORY, "pending"))
        self.assertEqual(snap["history"], [])
        self.assertEqual(snap["payload"]["sources"], [])

    def test_snapshot_excludes_household_ids_and_enforces_active_floor(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "OTA2201", "region", "AUCK", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "OTA2201", "network", "VECT", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "EMB1", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=False),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), T0, T0 + 3600),
                Entity("nz_emi", "EMB1", "Embedded", (), T0, T0 + 3600),
                *[
                    Entity(
                        "heatpump", f"hp_secret_{i}", f"Secret Lane {i}",
                        (("latitude", "51.5074"), ("electricity_tariff", "Octopus")), T0, T0 + 3600,
                    )
                    for i in range(6)
                ],
            ])
        obs: list[Observation] = []
        for s in range(12):
            ts = T0 + s * 300
            obs.append(Observation(ts, "nz_emi", "OTA2201", 20000.0 + s * 100.0, False, Quality.RECONCILED))
            obs.append(Observation(ts, "nz_emi", "EMB1", 500.0, False, Quality.RECONCILED))
            for i in range(6):
                obs.append(Observation(ts, "heatpump", f"hp_secret_{i}", 2.0 + i * 0.2, False, Quality.RECONCILED))
        self.store.write_observations(obs)

        snap = build_granularity_snapshot(self.analytics, self.clock)
        self.assertEqual(snap["status"], "ok")
        raw = json.dumps(snap, separators=(",", ":"))
        for forbidden in ("hp_secret_0", "Secret Lane", "51.5074", "Octopus", "fixed_cohort"):
            self.assertNotIn(forbidden, raw)
        by_src = {s["sourceId"]: s for s in snap["payload"]["sources"]}
        self.assertEqual([lv["level"] for lv in by_src["heatpump"]["levels"]], ["fleet_total", "per_active_mean"])
        self.assertEqual([lv["level"] for lv in by_src["nz_emi"]["levels"]], ["total", "island", "region", "network", "entity"])
        hp_fleet = by_src["heatpump"]["levels"][0]
        self.assertEqual(len(hp_fleet["traces"]["fleet_total"]), snap["payload"]["traceGrid"]["count"])
        self.assertIs(snap, build_granularity_snapshot(self.analytics, self.clock))

    def test_private_source_below_active_floor_is_suppressed(self) -> None:
        self.store.write_observations([
            Observation(T0 + s * 300, "heatpump", f"solo_{i}", 3.0, False, Quality.RECONCILED)
            for s in range(12) for i in range(3)
        ])
        snap = build_granularity_snapshot(self.analytics, self.clock)
        hp = snap["payload"]["sources"][0]
        for lv in hp["levels"]:
            self.assertEqual(lv["traces"], {})
            self.assertEqual(lv["windows"]["30d"]["rows"], [])


if __name__ == "__main__":
    unittest.main()
