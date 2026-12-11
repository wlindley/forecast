"""Contract unit tests for `InMemoryForecastLogStore` and `SqliteForecastLogStore`."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from forecast_data import INTERVAL_SECONDS
from forecasting.boundaries import ForecastLogStore, IssuedForecastRecord
from forecasting.forecast_log import InMemoryForecastLogStore, SqliteForecastLogStore

_T0 = 1_796_800_200  # Aligned 5m UTC epoch
_HP = "heatpump/fleet_total"
_NZ = "nz_emi/total/NZ"


def _rec(
    series_id: str,
    origin_utc: int,
    predicted_kw: float | None,
    *,
    forecaster_id: str = "persistence@1",
    horizon_seconds: int = 3600,
    target_quantile: float = 0.999,
    is_backfill: bool = False,
) -> IssuedForecastRecord:
    return IssuedForecastRecord(
        series_id=series_id,
        origin_utc=origin_utc,
        horizon_seconds=horizon_seconds,
        target_quantile=target_quantile,
        forecaster_id=forecaster_id,
        model_name="persistence",
        model_version="1",
        predicted_kw=predicted_kw,
        issued_at_utc=origin_utc + 10,
        is_backfill=is_backfill,
    )


class ForecastLogStoreContractTest(unittest.TestCase):
    def _assert_contract(self, store: ForecastLogStore) -> None:
        self.assertIsNone(store.latest_origin_utc())
        self.assertIsNone(store.latest_origin_utc(_HP))
        self.assertEqual(store.record_many(()), 0)

        with self.assertRaises(TypeError):
            store.record_many(["not-a-record"])  # type: ignore[list-item]

        r1 = _rec(_HP, _T0, 100.5, is_backfill=True)
        r2 = _rec(_HP, _T0 + INTERVAL_SECONDS, None, is_backfill=False)
        r3 = _rec(_HP, _T0 + 2 * INTERVAL_SECONDS, 105.0)
        r_nz = _rec(_NZ, _T0 + 3 * INTERVAL_SECONDS, 4500.0)
        r_other_h = _rec(_HP, _T0, 999.0, horizon_seconds=1800)

        # Unordered input still reads back strictly ordered by target_utc.
        self.assertEqual(store.record_many((r3, r1, r2, r_nz, r_other_h)), 5)

        # Write-once: duplicate key with different predicted_kw/forecaster_id is ignored, never overwritten.
        overwrite_attempt = _rec(_HP, _T0, 9999.0, forecaster_id="evil@9")
        self.assertEqual(store.record_many((overwrite_attempt, r2)), 0)

        self.assertEqual(
            store.existing_origins(_HP, _T0, _T0 + INTERVAL_SECONDS),
            frozenset({_T0, _T0 + INTERVAL_SECONDS}),
        )
        self.assertEqual(
            store.existing_origins(_HP, _T0, _T0 + 2 * INTERVAL_SECONDS, horizon_seconds=1800),
            frozenset({_T0}),
        )

        # Inclusive target_utc range, ordered ascending.
        got = store.read_by_target_range(_HP, r1.target_utc, r3.target_utc)
        self.assertEqual(got, (r1, r2, r3))
        self.assertEqual(got[0].predicted_kw, 100.5)
        self.assertTrue(got[0].is_backfill)
        self.assertTrue(got[1].abstained)
        self.assertEqual(store.read_by_target_range(_HP, r2.target_utc, r2.target_utc), (r2,))

        # latest_origin_utc globally and per-series.
        self.assertEqual(store.latest_origin_utc(), _T0 + 3 * INTERVAL_SECONDS)
        self.assertEqual(store.latest_origin_utc(_HP), _T0 + 2 * INTERVAL_SECONDS)
        self.assertEqual(store.latest_origin_utc(_NZ), _T0 + 3 * INTERVAL_SECONDS)
        self.assertIsNone(store.latest_origin_utc("unknown/series"))

        # Validation guards.
        with self.assertRaises(ValueError):
            store.existing_origins(_HP, _T0 + 300, _T0)
        with self.assertRaises(ValueError):
            store.read_by_target_range(_HP, _T0 + 300, _T0)
        with self.assertRaises(ValueError):
            store.latest_origin_utc("  ")

    def test_in_memory_and_sqlite_stores_pass_shared_contract(self) -> None:
        self._assert_contract(InMemoryForecastLogStore())
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            with SqliteForecastLogStore(db_path) as store:
                self._assert_contract(store)
            # Reopen verifies WAL durability across restarts.
            with SqliteForecastLogStore(db_path) as reopened:
                self.assertEqual(reopened.latest_origin_utc(_HP), _T0 + 2 * INTERVAL_SECONDS)
                recs = reopened.read_by_target_range(_HP, _T0 + 3600, _T0 + 3600 + 2 * INTERVAL_SECONDS)
                self.assertEqual(len(recs), 3)
                self.assertIsNone(recs[1].predicted_kw)


if __name__ == "__main__":
    unittest.main()
