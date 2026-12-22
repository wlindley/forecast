from __future__ import annotations

import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.nyiso_common import (
    NYISO_SOURCE_ID,
    NYISO_ZONES,
    nyiso_trading_day_grid_utc,
    parse_nyiso_timestamp_utc,
    parse_pal_csv,
)

HEADER = '"Time Stamp","Time Zone","Name","PTID","Load"\n'


def _row(ts: str, tz: str, name: str, ptid: str, load: str) -> str:
    return f'"{ts}","{tz}","{name}",{ptid},{load}\n'


class NyisoCommonTest(unittest.TestCase):
    def test_trading_day_grids_cover_dst_transitions(self) -> None:
        self.assertEqual(len(nyiso_trading_day_grid_utc(date(2025, 1, 15))), 288)
        self.assertEqual(len(nyiso_trading_day_grid_utc(date(2025, 11, 2))), 300)
        self.assertEqual(len(nyiso_trading_day_grid_utc(date(2025, 3, 9))), 276)

    def test_parse_timestamp_disambiguates_fall_back_and_rejects_mismatch(self) -> None:
        edt = parse_nyiso_timestamp_utc("11/02/2025 01:00:00", "EDT")
        est = parse_nyiso_timestamp_utc("11/02/2025 01:00:00", "EST")
        self.assertEqual(edt, to_epoch_utc(datetime(2025, 11, 2, 5, 0, tzinfo=timezone.utc)))
        self.assertEqual(est, to_epoch_utc(datetime(2025, 11, 2, 6, 0, tzinfo=timezone.utc)))
        self.assertEqual(est - edt, 3600)
        with self.assertRaises(ValueError):
            parse_nyiso_timestamp_utc("11/02/2025 01:00:00", "CST")
        with self.assertRaises(ValueError):
            parse_nyiso_timestamp_utc("01/15/2025 12:00:00", "EDT")
        with self.assertRaises(ValueError):
            parse_nyiso_timestamp_utc("07/15/2025 12:00:00", "EST")

    def test_parse_pal_csv_fills_normal_day_and_handles_missing_and_duplicates(self) -> None:
        day = date(2025, 1, 15)
        raw = HEADER + "".join([
            _row("01/15/2025 00:00:00", "EST", "N.Y.C.", "61761", ""),
            _row("01/15/2025 00:00:00", "EST", "N.Y.C.", "61761", "4500.5"),
            _row("01/15/2025 00:00:00", "EST", "N.Y.C.", "61761", ""),
            _row("01/15/2025 00:05:00", "EST", "N.Y.C.", "61761", ""),
            _row("01/15/2025 00:00:00", "EST", "UNKNOWN", "99999", "100.0"),
        ])
        batch = parse_pal_csv(raw, trading_date=day, quality=Quality.RECONCILED)
        self.assertEqual(len(batch.observations), 288 * len(NYISO_ZONES))
        by_key = {(o.timestamp_utc, o.entity_id): o for o in batch.observations}
        t0 = to_epoch_utc(datetime(2025, 1, 15, 5, 0, tzinfo=timezone.utc))
        self.assertEqual(by_key[(t0, "N.Y.C.")].source, NYISO_SOURCE_ID)
        self.assertEqual(by_key[(t0, "N.Y.C.")].load_kw, 4_500_500.0)
        self.assertFalse(by_key[(t0, "N.Y.C.")].is_missing)
        self.assertTrue(by_key[(t0 + 300, "N.Y.C.")].is_missing)
        self.assertIsNone(by_key[(t0 + 300, "N.Y.C.")].load_kw)
        self.assertNotIn((t0, "UNKNOWN"), by_key)

    def test_parse_pal_csv_dst_fall_back_and_spring_forward(self) -> None:
        fall_back = date(2025, 11, 2)
        fb_raw = HEADER + "".join([
            _row("11/02/2025 01:00:00", "EDT", "N.Y.C.", "61761", "4259.8"),
            _row("11/02/2025 01:00:00", "EST", "N.Y.C.", "61761", "4107.1"),
        ])
        fb_batch = parse_pal_csv(fb_raw, trading_date=fall_back, quality=Quality.RECONCILED, include_entities=frozenset({"N.Y.C."}))
        self.assertEqual(len(fb_batch.observations), 300)
        fb_by_ts = {o.timestamp_utc: o for o in fb_batch.observations}
        edt_kw = fb_by_ts[to_epoch_utc(datetime(2025, 11, 2, 5, 0, tzinfo=timezone.utc))].load_kw
        est_kw = fb_by_ts[to_epoch_utc(datetime(2025, 11, 2, 6, 0, tzinfo=timezone.utc))].load_kw
        assert edt_kw is not None and est_kw is not None
        self.assertAlmostEqual(edt_kw, 4_259_800.0)
        self.assertAlmostEqual(est_kw, 4_107_100.0)

        spring = date(2025, 3, 9)
        sp_raw = HEADER + "".join([
            _row("03/09/2025 01:55:00", "EST", "N.Y.C.", "61761", "4656.0"),
            _row("03/09/2025 03:00:00", "EDT", "N.Y.C.", "61761", "4632.0"),
        ])
        sp_batch = parse_pal_csv(sp_raw, trading_date=spring, quality=Quality.RECONCILED, include_entities=frozenset({"N.Y.C."}))
        self.assertEqual(len(sp_batch.observations), 276)

    def test_parse_pal_csv_drops_off_grid_rtd_cam_timestamps(self) -> None:
        day = date(2026, 12, 21)
        raw = HEADER + "".join([
            _row("12/21/2026 11:00:00", "EST", "N.Y.C.", "61761", "5729.0"),
            _row("12/21/2026 11:04:26", "EST", "N.Y.C.", "61761", "5777.0"),
            _row("12/21/2026 11:05:50", "EST", "N.Y.C.", "61761", "5730.0"),
        ])
        batch = parse_pal_csv(
            raw, trading_date=day, quality=Quality.RECONCILED,
            include_entities=frozenset({"N.Y.C."}),
        )
        by_ts = {o.timestamp_utc: o for o in batch.observations}
        t_1100 = to_epoch_utc(datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc))
        self.assertEqual(by_ts[t_1100].load_kw, 5_729_000.0)
        self.assertTrue(by_ts[t_1100 + 300].is_missing)

    def test_parse_pal_csv_live_mode_and_error_conditions(self) -> None:
        day = date(2026, 12, 21)
        t_1100 = to_epoch_utc(datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc))
        raw = HEADER + "".join([
            _row("12/21/2026 10:55:00", "EST", "N.Y.C.", "61761", "5700.0"),
            _row("12/21/2026 11:00:00", "EST", "N.Y.C.", "61761", "5729.0"),
            _row("12/21/2026 11:05:00", "EST", "N.Y.C.", "61761", ""),
        ])
        live = parse_pal_csv(
            raw, trading_date=day, quality=Quality.LIVE,
            include_entities=frozenset({"N.Y.C."}),
            start_utc=t_1100, end_utc=t_1100 + 600, fill_missing_grid=False,
        )
        self.assertEqual(len(live.observations), 2)
        self.assertEqual(live.observations[0].load_kw, 5_729_000.0)
        self.assertTrue(live.observations[1].is_missing)

        with self.assertRaises(ValueError):
            parse_pal_csv("bad,header\n1,2\n", trading_date=day, quality=Quality.RECONCILED)
        with self.assertRaises(ValueError):
            parse_pal_csv(HEADER, trading_date=day, quality=Quality.RECONCILED)
