"""Boundary tests for `forecasting.data_adapter` (`DuckDbContextLoader`)."""
from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Entity, HierarchyEntry, Observation, Quality, to_epoch_utc
from forecast_data.sources.registry import default_source_specs
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecasting.base import ContextLoader
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.models import HistoryPoint, HistorySpec, SeriesRef

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


class DuckDbContextLoaderCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name))
        self.loader = DuckDbContextLoader(self.store, default_source_specs())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_catalog(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "network", "VECTOR", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "EMB0111", "network", "VECTOR", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "network", "ORION", date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (), T0, T0 + 600),
                Entity("nz_emi", "ISL0661", "Islington", (), T0, T0 + 600),
                Entity("heatpump", "HP1", "Site 1", (), T0 - 86400, T0 + 600),
                Entity("heatpump", "HP2", "Site 2", (), T0 + 300, T0 + 600),
            ])

    def test_resolve_list_and_validation(self) -> None:
        self._seed_catalog()
        self.assertEqual(self.loader.resolve_series(SeriesRef("nz_emi", "total")), SeriesRef("nz_emi", "total", "NZ"))
        self.assertEqual(
            self.loader.list_series("nz_emi", "network"),
            (SeriesRef("nz_emi", "network", "ORION"), SeriesRef("nz_emi", "network", "VECTOR")),
        )
        self.assertEqual(
            self.loader.list_series("nz_emi", "entity"),
            (SeriesRef("nz_emi", "entity", "ISL0661"), SeriesRef("nz_emi", "entity", "OTA2201")),
        )
        self.assertEqual(
            self.loader.list_series("heatpump", "fixed_cohort", cohort_before_utc=T0),
            (SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0),),
        )
        for bad in (SeriesRef("nz_emi", "network"), SeriesRef("unknown", "total"), SeriesRef("heatpump", "network", "X")):
            with self.assertRaises(ValueError):
                self.loader.resolve_series(bad)

    def test_load_context_target_and_actual_across_hierarchy_and_fleet(self) -> None:
        self._seed_catalog()
        self.store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "EMB0111", 50.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "ISL0661", -20.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "OTA2201", None, True, Quality.LIVE),
            Observation(T0 + 600, "nz_emi", "OTA2201", 999.0, False, Quality.LIVE),
            Observation(T0, "heatpump", "HP1", 2.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "HP2", 4.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "heatpump", "HP1", 3.0, False, Quality.LIVE),
            Observation(T0 + 600, "heatpump", "HP1", 50.0, False, Quality.LIVE),
        ])
        self.assertIsInstance(self.loader, ContextLoader)
        vec = SeriesRef("nz_emi", "network", "VECTOR")
        ctx = self.loader.load_context(vec, as_of_utc=T0 + 300, history_spec=HistorySpec(600))
        self.assertEqual(ctx.timezone, "Pacific/Auckland")
        self.assertEqual(ctx.target.points, (HistoryPoint(T0, 100.0, 1), HistoryPoint(T0 + 300, None, 0)))
        self.assertEqual(self.loader.load_actual(vec, T0 + 600), HistoryPoint(T0 + 600, 999.0, 1))
        self.assertIsNone(self.loader.load_actual(vec, T0 + 900))
        self.assertEqual(
            self.loader.load_context(SeriesRef("nz_emi", "total"), T0, HistorySpec(300)).target.points,
            (HistoryPoint(T0, 80.0, 2),),
        )
        self.assertEqual(
            self.loader.load_context(SeriesRef("heatpump", "per_active_mean"), T0, HistorySpec(300)).target.points,
            (HistoryPoint(T0, 3.0, 2),),
        )
        coh = self.loader.load_context(SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0), T0 + 300, HistorySpec(600))
        self.assertEqual(coh.cohort_size, 1)
        self.assertEqual(coh.target.points, (HistoryPoint(T0, 2.0, 1), HistoryPoint(T0 + 300, 3.0, 1)))


if __name__ == "__main__":
    unittest.main()
