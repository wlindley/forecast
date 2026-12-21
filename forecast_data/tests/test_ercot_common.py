from __future__ import annotations

import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.ercot_common import (
    ERCOT_DEMAND_ENTITY_ID,
    ERCOT_ESR_ENTITY_ID,
    ErcotCredentials,
    ErcotIntervalAccumulator,
    ercot_local_query_window,
    ercot_trading_day_grid_utc,
    parse_dst_flag,
    resolve_ercot_timestamp_utc,
)


def _page(rows: list[list[object]], *, lower_names: bool = False) -> dict[str, object]:
    names = ["AGCExecTime", "DSTFlag", "AGCExecTimeUTC", "SystemDemand", "ESRChargingMW"]
    if lower_names:
        names = [n.lower() for n in names]
    return {"fields": [{"name": n} for n in names], "data": rows}


class ErcotCommonTest(unittest.TestCase):
    def test_credentials_validation_and_repr_redaction(self) -> None:
        creds = ErcotCredentials(" user@example.com ", " super-pw ", " sub-key ")
        self.assertEqual((creds.username, creds.password, creds.subscription_key), ("user@example.com", "super-pw", "sub-key"))
        for secret in ("user@example.com", "super-pw", "sub-key"):
            self.assertNotIn(secret, repr(creds))
        with self.assertRaises(ValueError):
            ErcotCredentials("", "pw", "key")

    def test_trading_day_grids_and_dst_query_windows(self) -> None:
        self.assertEqual(len(ercot_trading_day_grid_utc(date(2025, 6, 1))), 288)
        self.assertEqual(len(ercot_trading_day_grid_utc(date(2026, 3, 8))), 276)
        self.assertEqual(len(ercot_trading_day_grid_utc(date(2025, 11, 2))), 300)
        lo, hi = ercot_local_query_window(
            to_epoch_utc(datetime(2025, 11, 2, 6, 30, tzinfo=timezone.utc)),
            to_epoch_utc(datetime(2025, 11, 2, 7, 15, tzinfo=timezone.utc)),
        )
        self.assertLess(lo, hi)
        self.assertEqual(ercot_local_query_window(
            to_epoch_utc(datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)),
            to_epoch_utc(datetime(2025, 6, 1, 12, 30, tzinfo=timezone.utc)),
        ), ("2025-06-01T07:00:00", "2025-06-01T07:29:59"))
        with self.assertRaises(ValueError):
            ercot_local_query_window(1000, 900)

    def test_dst_flag_and_fallback_duplicate_deduplication(self) -> None:
        self.assertTrue(all(parse_dst_flag(v) for v in (True, "Y", "y", "true", "1")))
        self.assertFalse(any(parse_dst_flag(v) for v in (False, "N", "n", "false", "0", "", None)))
        with self.assertRaises(ValueError):
            parse_dst_flag("maybe")
        ts_cdt, ok_cdt = resolve_ercot_timestamp_utc("2025-11-02T01:13:33", False, "2025-11-02T06:13:33Z")
        ts_bad, ok_bad = resolve_ercot_timestamp_utc("2025-11-02T01:13:33", False, "2025-11-02T07:13:33Z")
        ts_cst, ok_cst = resolve_ercot_timestamp_utc("2025-11-02T01:13:33", True, "2025-11-02T07:13:33Z")
        self.assertEqual((ok_cdt, ok_bad, ok_cst), (True, False, True))
        self.assertEqual(ts_cdt, ts_bad)
        self.assertEqual(ts_cst - ts_cdt, 3600.0)

        acc = ErcotIntervalAccumulator()
        acc.add_page(_page([
            ["2025-11-02T01:13:33", False, "2025-11-02T06:13:33Z", 40.0, -2.0],
            ["2025-11-02T01:13:33", False, "2025-11-02T07:13:33Z", 99.0, 99.0],
            ["2025-11-02T01:13:33", True, "2025-11-02T07:13:33Z", 50.0, 3.0],
        ]))
        self.assertEqual(acc.sample_count, 2)
        by_key = {(o.timestamp_utc, o.entity_id): o.load_kw for o in acc.build(Quality.RECONCILED).observations}
        t_cdt = to_epoch_utc(datetime(2025, 11, 2, 6, 10, tzinfo=timezone.utc))
        t_cst = to_epoch_utc(datetime(2025, 11, 2, 7, 10, tzinfo=timezone.utc))
        self.assertEqual(by_key[(t_cdt, ERCOT_DEMAND_ENTITY_ID)], 40_000.0)
        self.assertEqual(by_key[(t_cdt, ERCOT_ESR_ENTITY_ID)], -2_000.0)
        self.assertEqual(by_key[(t_cst, ERCOT_DEMAND_ENTITY_ID)], 50_000.0)
        self.assertEqual(by_key[(t_cst, ERCOT_ESR_ENTITY_ID)], 3_000.0)

    def test_case_insensitive_averaging_missing_slots_and_empty_data(self) -> None:
        empty = ErcotIntervalAccumulator()
        self.assertEqual(empty.add_page({"fields": [], "data": []}), 0)
        self.assertEqual(empty.build(Quality.RECONCILED, expected_timestamps=(1750000200,)).observations, ())

        t0 = to_epoch_utc(datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc))
        acc = ErcotIntervalAccumulator()
        acc.add_page(_page([
            ["2025-06-01T07:00:02", "N", "2025-06-01T12:00:02Z", 40.0, 2.0],
            ["2025-06-01T07:04:58", "N", "2025-06-01T12:04:58Z", 42.0, -4.0],
            ["2025-06-01T07:05:00", "N", "2025-06-01T12:05:00Z", 50.0, 1.0],
        ], lower_names=True), start_utc=t0, end_utc=t0 + 300)
        batch = acc.build(
            Quality.RECONCILED,
            expected_timestamps=(t0, t0 + 300),
            include_entities=frozenset({ERCOT_DEMAND_ENTITY_ID}),
        )
        self.assertEqual([(o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing) for o in batch.observations], [
            (t0, ERCOT_DEMAND_ENTITY_ID, 41_000.0, False),
            (t0 + 300, ERCOT_DEMAND_ENTITY_ID, None, True),
        ])


if __name__ == "__main__":
    unittest.main()
