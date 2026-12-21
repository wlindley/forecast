from __future__ import annotations

import unittest
from datetime import date, datetime, timezone

import requests

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.nyiso_client import (
    DEFAULT_OASIS_BASE_URL,
    NyisoClient,
    nyiso_dates_for_window,
    pal_csv_url,
)
from forecast_data.tests.fakes import FakeHttpClient, make_http_error

HEADER = '"Time Stamp","Time Zone","Name","PTID","Load"\n'


def _csv_bytes(*rows: str, bom: bool = False) -> bytes:
    payload = HEADER + "".join(rows)
    return payload.encode("utf-8-sig" if bom else "utf-8")


class NyisoClientTest(unittest.TestCase):
    def test_pal_csv_url_and_window_dates(self) -> None:
        self.assertEqual(
            pal_csv_url(date(2026, 12, 21)),
            f"{DEFAULT_OASIS_BASE_URL}/2026/12/21/pal-20261221.csv",
        )
        t_est_end = to_epoch_utc(datetime(2025, 1, 15, 5, 5, tzinfo=timezone.utc))
        self.assertEqual(
            nyiso_dates_for_window(t_est_end - 600, t_est_end),
            (date(2025, 1, 14), date(2025, 1, 15)),
        )
        t_edt_end = to_epoch_utc(datetime(2025, 7, 15, 4, 5, tzinfo=timezone.utc))
        self.assertEqual(
            nyiso_dates_for_window(t_edt_end - 600, t_edt_end),
            (date(2025, 7, 14), date(2025, 7, 15)),
        )
        self.assertEqual(nyiso_dates_for_window(t_est_end, t_est_end), ())

    def test_fetch_day_decodes_utf8_bom(self) -> None:
        day = date(2025, 1, 15)
        body = _csv_bytes('"01/15/2025 00:00:00","EST","WEST",61752,1500.0\n', bom=True)
        http = FakeHttpClient(routes={pal_csv_url(day): body})
        batch = NyisoClient(http).fetch_day(
            day, quality=Quality.RECONCILED, include_entities=frozenset({"WEST"})
        )
        self.assertEqual(len(batch.observations), 288)
        self.assertEqual(batch.observations[0].load_kw, 1_500_000.0)

    def test_fetch_live_window_crosses_midnight_et_and_ignores_latest_404(self) -> None:
        prev_day, curr_day = date(2025, 1, 14), date(2025, 1, 15)
        start_utc = to_epoch_utc(datetime(2025, 1, 15, 4, 55, tzinfo=timezone.utc))
        end_utc = to_epoch_utc(datetime(2025, 1, 15, 5, 10, tzinfo=timezone.utc))
        prev_body = _csv_bytes('"01/14/2025 23:55:00","EST","N.Y.C.",61761,4400.0\n')

        def handler(url: str, _hdrs: object) -> bytes:
            if url == pal_csv_url(prev_day):
                return prev_body
            raise make_http_error(404, url)

        client = NyisoClient(FakeHttpClient(handler=handler))
        batch = client.fetch_live_window(
            start_utc, end_utc, include_entities=frozenset({"N.Y.C."})
        )
        self.assertEqual(len(batch.observations), 1)
        self.assertEqual(batch.observations[0].timestamp_utc, start_utc)
        self.assertEqual(batch.observations[0].quality, Quality.LIVE)

    def test_fetch_live_window_propagates_prior_404_and_5xx(self) -> None:
        prev_day, curr_day = date(2025, 1, 14), date(2025, 1, 15)
        start_utc = to_epoch_utc(datetime(2025, 1, 15, 4, 55, tzinfo=timezone.utc))
        end_utc = to_epoch_utc(datetime(2025, 1, 15, 5, 10, tzinfo=timezone.utc))

        def prior_404(url: str, _hdrs: object) -> bytes:
            raise make_http_error(404, url)

        with self.assertRaises(requests.HTTPError):
            NyisoClient(FakeHttpClient(handler=prior_404)).fetch_live_window(start_utc, end_utc)

        def curr_503(url: str, _hdrs: object) -> bytes:
            if url == pal_csv_url(prev_day):
                return _csv_bytes('"01/14/2025 23:55:00","EST","N.Y.C.",61761,4400.0\n')
            if url == pal_csv_url(curr_day):
                raise make_http_error(503, url)
            raise AssertionError(url)

        with self.assertRaises(requests.HTTPError):
            NyisoClient(FakeHttpClient(handler=curr_503)).fetch_live_window(start_utc, end_utc)
