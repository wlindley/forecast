import json
import unittest
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

import requests

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.nz_emi_common import NZ_SOURCE_ID
from forecast_data.sources.nz_emi_live import (
    API_KEY_HEADER,
    NzEmiAuthError,
    NzEmiLiveClient,
    parse_rtd_json,
    resolve_nz_interval_utc,
)
from forecast_data.tests.fakes import FakeHttpClient, make_http_error


class NzEmiLiveParserTest(unittest.TestCase):
    def test_resolve_nz_interval_utc_normal_and_fallback_dst_via_run_datetime(self):
        # Summer NZDT (+13:00) and winter NZST (+12:00).
        self.assertEqual(
            resolve_nz_interval_utc("2026-12-04T00:00:00"),
            to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc)),
        )
        self.assertEqual(
            resolve_nz_interval_utc("2026-06-01T00:00:00"),
            to_epoch_utc(datetime(2026, 5, 31, 12, 0, tzinfo=timezone.utc)),
        )
        # Fall-back DST (2026-04-05 02:00 occurs twice: +13:00 then +12:00).
        t_nzdt = resolve_nz_interval_utc("2026-04-05T02:00:00", "2026-04-04T12:59:02Z")
        t_nzst = resolve_nz_interval_utc("2026-04-05T02:00:00", "2026-04-04T13:59:02")
        self.assertEqual(t_nzdt, to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc)))
        self.assertEqual(t_nzst, to_epoch_utc(datetime(2026, 4, 4, 14, 0, tzinfo=timezone.utc)))
        self.assertEqual(t_nzst - t_nzdt, 3600)
        # Explicit offset passes straight through.
        self.assertEqual(resolve_nz_interval_utc("2026-04-05T02:00:00+12:00"), t_nzst)

    def test_parse_rtd_json_sums_multi_unit_preserves_negative_and_handles_missing(self):
        payload = [
            {
                "PointOfConnectionCode": "ARI1102",
                "FiveMinuteIntervalDatetime": "2026-12-04T00:00:00",
                "RunDateTime": "2026-12-03T10:59:02Z",
                "SPDLoadMegawatt": 0.0,
                "SPDGenerationMegawatt": 20.0,
                "DollarsPerMegawattHour": 20.41,
            },
            {
                "PointOfConnectionCode": "ARI1102",
                "FiveMinuteIntervalDatetime": "2026-12-04T00:00:00",
                "RunDateTime": "2026-12-03T10:59:02Z",
                "SPDLoadMegawatt": 7.461,
                "SPDGenerationMegawatt": 0.0,
                "DollarsPerMegawattHour": 20.41,
            },
            {
                "PointOfConnectionCode": "ABY0111",
                "FiveMinuteIntervalDatetime": "2026-12-04T00:00:00",
                "RunDateTime": "2026-12-03T10:59:02Z",
                "SPDLoadMegawatt": -3.8,
                "SPDGenerationMegawatt": 0.0,
                "DollarsPerMegawattHour": 17.5,
            },
            {
                "PointOfConnectionCode": "OTA2201",
                "FiveMinuteIntervalDatetime": "2026-12-04T00:05:00",
                "RunDateTime": "2026-12-03T11:04:02Z",
                "SPDLoadMegawatt": None,
                "SPDGenerationMegawatt": None,
                "DollarsPerMegawattHour": None,
            },
        ]
        batch = parse_rtd_json(json.dumps({"value": payload}).encode("utf-8"))
        self.assertEqual(len(batch.observations), 3)
        by_poc = {o.entity_id: o for o in batch.observations}
        ari_kw = by_poc["ARI1102"].load_kw
        aby_kw = by_poc["ABY0111"].load_kw
        assert ari_kw is not None and aby_kw is not None
        self.assertAlmostEqual(ari_kw, 7461.0)
        self.assertAlmostEqual(aby_kw, -3800.0)
        self.assertTrue(by_poc["OTA2201"].is_missing)
        self.assertEqual(by_poc["ARI1102"].quality, Quality.LIVE)
        self.assertEqual(by_poc["ARI1102"].source, NZ_SOURCE_ID)
        cov_ari = {c.name: c.value for c in batch.covariates if c.entity_id == "ARI1102"}
        self.assertAlmostEqual(cov_ari["generation_kw"], 20000.0)
        self.assertAlmostEqual(cov_ari["price_nzd_per_mwh"], 20.41)

        with self.assertRaises(ValueError):
            parse_rtd_json('{"unexpected": 1}')


class NzEmiLiveClientTest(unittest.TestCase):
    def test_rejects_empty_api_key_or_non_positive_page_size(self):
        with self.assertRaises(NzEmiAuthError):
            NzEmiLiveClient(FakeHttpClient(), "   ")
        with self.assertRaises(ValueError):
            NzEmiLiveClient(FakeHttpClient(), "key", page_size=0)
        client = NzEmiLiveClient(FakeHttpClient(), "key")
        t0 = to_epoch_utc(datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(client.fetch_window(t0, t0).observations, ())
        with self.assertRaises(ValueError):
            client.fetch_window(t0 + 300, t0)

    def test_fetch_window_paginates_merges_straddling_poc_and_filters_half_open(self):
        t0 = to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc))  # 02:00 +13:00
        t1 = t0 + 3600  # 02:00 +12:00
        page0 = [
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T12:59:00Z", "SPDLoadMegawatt": 2.0, "SPDGenerationMegawatt": 10.0, "DollarsPerMegawattHour": 30.0},
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T13:59:00Z", "SPDLoadMegawatt": 99.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
        ]
        page1 = [
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T12:59:00Z", "SPDLoadMegawatt": 5.5, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
        ]

        def handler(url: str, headers: Mapping[str, str] | None) -> bytes:
            del headers
            qs = parse_qs(urlparse(url).query)
            skip = int(qs["$skip"][0])
            return json.dumps(page0 if skip == 0 else page1).encode()

        http = FakeHttpClient(handler=handler)
        client = NzEmiLiveClient(http, "super-secret-key", base_url="https://emi.test/rtd/", page_size=2)
        # Window [t0, t1) includes fold=0 (+13:00) and excludes fold=1 (+12:00).
        batch = client.fetch_window(t0, t1, poc="ARI1102")
        self.assertEqual(len(http.calls), 2)
        self.assertEqual(http.calls[0].headers[API_KEY_HEADER], "super-secret-key")
        self.assertIn("PointOfConnectionCode eq 'ARI1102'", parse_qs(urlparse(http.calls[0].url).query)["$filter"][0])
        self.assertEqual(len(batch.observations), 1)
        self.assertEqual(batch.observations[0].timestamp_utc, t0)
        obs_kw = batch.observations[0].load_kw
        assert obs_kw is not None
        self.assertAlmostEqual(obs_kw, 7500.0)

    def test_fetch_window_maps_401_and_403_to_auth_error_without_leaking_key(self):
        secret = "TOP-SECRET-NZ-KEY-999"
        t0 = to_epoch_utc(datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc))

        def _failing(code: int) -> Callable[[str, Mapping[str, str] | None], bytes]:
            def _raise(url: str, _h: Mapping[str, str] | None) -> bytes:
                raise make_http_error(code, url)
            return _raise

        for status in (401, 403):
            http = FakeHttpClient(handler=_failing(status))
            client = NzEmiLiveClient(http, secret, base_url="https://emi.test/rtd/")
            with self.subTest(status=status), self.assertRaises(NzEmiAuthError) as ctx:
                client.fetch_window(t0, t0 + 300)
            self.assertIn(str(status), str(ctx.exception))
            self.assertNotIn(secret, str(ctx.exception))

        # Non-auth HTTP errors propagate unchanged.
        http_500 = FakeHttpClient(handler=_failing(500))
        with self.assertRaises(requests.HTTPError):
            NzEmiLiveClient(http_500, secret, base_url="https://emi.test/rtd/").fetch_window(t0, t0 + 300)
