"""Boundary tests for `forecasting.data_adapter` (`DuckDbContextLoader`)."""
from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Entity, HierarchyEntry, to_epoch_utc
from forecast_data.sources.registry import default_source_specs
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.models import SeriesRef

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


if __name__ == "__main__":
    unittest.main()
