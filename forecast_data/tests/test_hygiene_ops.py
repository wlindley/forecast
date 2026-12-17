from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import datetime, timezone

from forecast_data.hygiene import CleanerRuleReport, LoadBoundsCleaner, ObservationCleaner
from forecast_data.models import Observation, Quality, to_epoch_utc
from forecast_data.sources.heatpump import HEATPUMP_LOAD_CLEANER
from forecast_data.sources.nz_emi import NZ_EMI_LOAD_CLEANER
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore

T_NOV = to_epoch_utc(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc))
T_DEC = to_epoch_utc(datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))


class _BlockedEntityCleaner(ObservationCleaner):

    def __init__(self, blocked_id: str) -> None:
        self._blocked_id = blocked_id

    @property
    def name(self) -> str:
        return "blocked_entity"

    def is_valid_load(self, load_kw: float, *, entity_id: str = "", timestamp_utc: int = 0) -> bool:
        del load_kw, timestamp_utc
        return entity_id != self._blocked_id


class StorageHygieneOpsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.store = DuckDbParquetStore(self.data_dir)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_sql_hygiene_dry_run_clean_leaves_unaffected_partitions_and_nz_emi_intact(self) -> None:
        self.store.write_observations([
            Observation(T_NOV, "heatpump", "10", 2.5, False, Quality.RECONCILED),
            Observation(T_DEC, "heatpump", "429", 1456.67, False, Quality.RECONCILED),
            Observation(T_DEC + 300, "heatpump", "700", -1529.35, False, Quality.RECONCILED),
            Observation(T_DEC + 600, "heatpump", "10", 3.0, False, Quality.RECONCILED),
            Observation(T_DEC, "nz_emi", "ISL0661", -500.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(T_DEC + 900, "heatpump", "509", 488.99, False, Quality.LIVE),
                Observation(T_DEC + 1200, "heatpump", "10", 1.5, False, Quality.LIVE),
                Observation(T_DEC + 900, "nz_emi", "ISL0661", -250.0, False, Quality.LIVE),
            ])
        nov_part = self.store.partition_path("observations", "heatpump", 2026, 11)
        nov_stat_before = (nov_part.stat().st_ino, nov_part.stat().st_mtime_ns)

        dry = self.store.run_hygiene("heatpump", (HEATPUMP_LOAD_CLEANER,), dry_run=True)
        self.assertEqual((dry.partitions_scanned, dry.partitions_modified), (2, 0))
        self.assertEqual((dry.parquet_rows_flagged, dry.sqlite_rows_flagged, dry.total_rows_flagged), (2, 1, 3))
        self.assertEqual(dry.by_rule, (CleanerRuleReport("load_bounds", 3),))

        clean = self.store.run_hygiene("heatpump", (HEATPUMP_LOAD_CLEANER,), dry_run=False)
        self.assertEqual((clean.partitions_scanned, clean.partitions_modified), (2, 1))
        self.assertEqual((clean.parquet_rows_flagged, clean.sqlite_rows_flagged), (2, 1))
        self.assertEqual((nov_part.stat().st_ino, nov_part.stat().st_mtime_ns), nov_stat_before)

        after = self.store.run_hygiene("heatpump", (HEATPUMP_LOAD_CLEANER,), dry_run=True)
        self.assertEqual(after.total_rows_flagged, 0)
        with self.store.open_query_connection() as con:
            hp_rows = con.execute(
                "SELECT entity_id, load_kw, is_missing FROM v_observations "
                "WHERE source = 'heatpump' ORDER BY timestamp_utc, entity_id"
            ).fetchall()
            nz_rows = con.execute(
                "SELECT load_kw, is_missing FROM v_observations WHERE source = 'nz_emi' ORDER BY timestamp_utc"
            ).fetchall()
        self.assertEqual(hp_rows, [
            ("10", 2.5, False),
            ("429", None, True),
            ("700", None, True),
            ("10", 3.0, False),
            ("509", None, True),
            ("10", 1.5, False),
        ])
        self.assertEqual(nz_rows, [(-500.0, False), (-250.0, False)])

    def test_python_fallback_cleaner_works_across_parquet_and_sqlite(self) -> None:
        self.store.write_observations([
            Observation(T_DEC, "heatpump", "bad_meter", 2.0, False, Quality.RECONCILED),
            Observation(T_DEC + 300, "heatpump", "good_meter", 30.0, False, Quality.RECONCILED),
            Observation(T_DEC + 600, "heatpump", "good_meter", 3.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(T_DEC + 900, "heatpump", "bad_meter", 1.0, False, Quality.LIVE),
                Observation(T_DEC + 1200, "heatpump", "good_meter", 1.2, False, Quality.LIVE),
            ])
        cleaners = (LoadBoundsCleaner(min_load_kw=-0.1, max_load_kw=25.0), _BlockedEntityCleaner("bad_meter"))

        dry = self.store.run_hygiene("heatpump", cleaners, dry_run=True)
        self.assertEqual((dry.partitions_modified, dry.parquet_rows_flagged, dry.sqlite_rows_flagged), (0, 2, 1))
        self.assertEqual(
            dry.by_rule,
            (CleanerRuleReport("load_bounds", 1), CleanerRuleReport("blocked_entity", 2)),
        )

        applied = self.store.run_hygiene("heatpump", cleaners, dry_run=False)
        self.assertEqual((applied.partitions_modified, applied.total_rows_flagged), (1, 3))
        self.assertEqual(self.store.run_hygiene("heatpump", cleaners, dry_run=True).total_rows_flagged, 0)
        self.assertEqual(self.store.run_hygiene("heatpump", (), dry_run=True).partitions_scanned, 0)

    def test_nz_emi_load_bounds_preserves_signed_load_and_flags_outliers(self) -> None:
        self.store.write_observations([
            Observation(T_DEC, "nz_emi", "TWI2201", 600_000.0, False, Quality.RECONCILED),
            Observation(T_DEC + 300, "nz_emi", "BEN2201", -500_000.0, False, Quality.RECONCILED),
            Observation(T_DEC + 600, "nz_emi", "OTA2201", 2_500_000.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(T_DEC + 900, "nz_emi", "OTA2201", -2_500_000.0, False, Quality.LIVE),
                Observation(T_DEC + 1200, "nz_emi", "OTA2201", 150_000.0, False, Quality.LIVE),
            ])
        dry = self.store.run_hygiene("nz_emi", (NZ_EMI_LOAD_CLEANER,), dry_run=True)
        self.assertEqual((dry.parquet_rows_flagged, dry.sqlite_rows_flagged), (1, 1))
        applied = self.store.run_hygiene("nz_emi", (NZ_EMI_LOAD_CLEANER,), dry_run=False)
        self.assertEqual((applied.parquet_rows_flagged, applied.sqlite_rows_flagged), (1, 1))
        self.assertEqual(self.store.run_hygiene("nz_emi", (NZ_EMI_LOAD_CLEANER,), dry_run=True).total_rows_flagged, 0)
        with self.store.open_query_connection() as con:
            rows = con.execute(
                "SELECT entity_id, load_kw, is_missing FROM v_observations "
                "WHERE source = 'nz_emi' ORDER BY timestamp_utc"
            ).fetchall()
        self.assertEqual(rows, [
            ("TWI2201", 600_000.0, False),
            ("BEN2201", -500_000.0, False),
            ("OTA2201", None, True),
            ("OTA2201", None, True),
            ("OTA2201", 150_000.0, False),
        ])


if __name__ == "__main__":
    unittest.main()
