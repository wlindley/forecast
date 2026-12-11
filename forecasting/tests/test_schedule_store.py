"""Contract unit tests for `InMemoryForecasterScheduleStore` and `SqliteForecasterScheduleStore`."""
from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from forecasting.boundaries import ActiveForecasterEntry, ForecasterScheduleStore
from forecasting.canonical import ScheduleRuleError
from forecasting.schedule_store import InMemoryForecasterScheduleStore, SqliteForecasterScheduleStore
from forecasting.sqlite_schema import ForecastingSchemaError

_PT = ZoneInfo("America/Los_Angeles")
_SAT1 = int(datetime(2026, 11, 7, 0, 0, tzinfo=_PT).timestamp())
_SUN1 = int(datetime(2026, 11, 8, 12, 0, tzinfo=_PT).timestamp())
_SAT2 = int(datetime(2026, 11, 14, 0, 0, tzinfo=_PT).timestamp())


class ForecasterScheduleStoreContractTest(unittest.TestCase):
    def _assert_contract(self, store: ForecasterScheduleStore) -> None:
        self.assertEqual(store.list_entries(), ())
        self.assertIsNone(store.latest())
        self.assertIsNone(store.active_at(_SAT1))

        with self.assertRaises(TypeError):
            store.append("not-an-entry")  # type: ignore[arg-type]

        e1 = ActiveForecasterEntry(
            _SAT1, "persistence@1", "persistence", "1",
            params=(("max_staleness_seconds", 3600),), recorded_at_utc=_SAT1, reason="Bootstrap",
        )
        e2 = ActiveForecasterEntry(
            _SUN1, "lgbm@2", "lgbm", "2",
            params=(("alpha", 0.999), ("use_covs", True)), artifact_id="lgbm-art-1",
            recorded_at_utc=_SUN1, reason="Weekend promotion",
        )
        self.assertEqual(store.append(e1), e1)
        self.assertEqual(store.latest(), e1)
        self.assertEqual(store.list_entries(), (e1,))

        # Non-monotonic (equal or earlier) transitions rejected with ScheduleRuleError.
        with self.assertRaises(ScheduleRuleError):
            store.append(ActiveForecasterEntry(_SAT1, "other@1", "other", "1"))
        with self.assertRaises(ScheduleRuleError):
            store.append(ActiveForecasterEntry(_SAT1 - 7 * 86400, "other@1", "other", "1"))

        self.assertEqual(store.append(e2), e2)
        self.assertEqual(store.latest(), e2)
        self.assertEqual(store.list_entries(), (e1, e2))

        # active_at before, on, between, and after transitions.
        self.assertIsNone(store.active_at(_SAT1 - 300))
        self.assertEqual(store.active_at(_SAT1), e1)
        self.assertEqual(store.active_at(_SUN1 - 300), e1)
        self.assertEqual(store.active_at(_SUN1), e2)
        self.assertEqual(store.active_at(_SAT2), e2)

        with self.assertRaises(ValueError):
            store.active_at(_SAT1 + 1)

    def test_in_memory_and_sqlite_stores_pass_shared_contract(self) -> None:
        self._assert_contract(InMemoryForecasterScheduleStore())
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "nested" / "forecasting.sqlite"
            with SqliteForecasterScheduleStore(db_path) as store:
                self._assert_contract(store)
            # Reopen verifies WAL durability and exact params/artifact roundtrip.
            with SqliteForecasterScheduleStore(db_path) as reopened:
                entries = reopened.list_entries()
                self.assertEqual(len(entries), 2)
                self.assertEqual(entries[1].forecaster_id, "lgbm@2")
                self.assertEqual(entries[1].params_dict, {"alpha": 0.999, "use_covs": True})
                self.assertEqual(entries[1].artifact_id, "lgbm-art-1")

    def test_sqlite_rejects_incompatible_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            con = sqlite3.connect(db_path)
            con.execute("CREATE TABLE forecasting_schema_meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("INSERT INTO forecasting_schema_meta VALUES ('schema_version', '999')")
            con.commit()
            con.close()
            with self.assertRaises(ForecastingSchemaError):
                SqliteForecasterScheduleStore(db_path)

    def test_sqlite_rejects_corrupt_params_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            with SqliteForecasterScheduleStore(db_path):
                pass
            con = sqlite3.connect(db_path)
            con.execute(
                "INSERT INTO active_forecaster_schedule VALUES (?, 'persistence@1', 'persistence', '1', '[]', NULL, 0, '')",
                (_SAT1,),
            )
            con.commit()
            con.close()
            with SqliteForecasterScheduleStore(db_path) as store:
                with self.assertRaises(ValueError):
                    store.list_entries()


if __name__ == "__main__":
    unittest.main()
