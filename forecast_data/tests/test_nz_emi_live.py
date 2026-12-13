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
        self.assertEqual(
            resolve_nz_interval_utc("2026-12-04T00:00:00"),
            to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc)),
        )
        self.assertEqual(
            resolve_nz_interval_utc("2026-06-01T00:00:00"),
            to_epoch_utc(datetime(2026, 5, 31, 12, 0, tzinfo=timezone.utc)),
        )
        t_nzdt = resolve_nz_interval_utc("2026-04-05T02:00:00", "2026-04-04T12:59:02Z")
        t_nzst = resolve_nz_interval_utc("2026-04-05T02:00:00", "2026-04-04T13:59:02")
        self.assertEqual(t_nzdt, to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc)))
        self.assertEqual(t_nzst, to_epoch_utc(datetime(2026, 4, 4, 14, 0, tzinfo=timezone.utc)))
        self.assertEqual(t_nzst - t_nzdt, 3600)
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
    def test_rejects_empty_api_key_or_non_positive_max_intervals(self):
        with self.assertRaises(NzEmiAuthError):
            NzEmiLiveClient(FakeHttpClient(), "   ")
        with self.assertRaises(ValueError):
            NzEmiLiveClient(FakeHttpClient(), "key", max_intervals_per_request=0)
        with self.assertRaises(ValueError):
            NzEmiLiveClient(FakeHttpClient(), "key", max_intervals_per_request=True)
        client = NzEmiLiveClient(FakeHttpClient(), "key")
        t0 = to_epoch_utc(datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(client.fetch_window(t0, t0).observations, ())
        with self.assertRaises(ValueError):
            client.fetch_window(t0 + 300, t0)

    def test_fetch_window_uses_emi_valid_odata_filter_and_chunks_intervals(self):
        t0 = to_epoch_utc(datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc))
        t1 = t0 + 900
        rows_chunk0 = [
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:00:00", "RunDateTime": "2026-12-05T10:59:00Z", "SPDLoadMegawatt": 2.0, "SPDGenerationMegawatt": 10.0, "DollarsPerMegawattHour": 30.0},
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:00:00", "RunDateTime": "2026-12-05T10:59:00Z", "SPDLoadMegawatt": 5.5, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
        ]
        rows_chunk1 = [
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:10:00", "RunDateTime": "2026-12-05T11:09:00Z", "SPDLoadMegawatt": 4.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 25.0},
        ]

        def handler(url: str, _headers: Mapping[str, str] | None) -> bytes:
            flt = parse_qs(urlparse(url).query)["$filter"][0]
            return json.dumps(rows_chunk0 if "ge 1" in flt else rows_chunk1).encode()

        http = FakeHttpClient(handler=handler)
        client = NzEmiLiveClient(http, "super-secret-key", base_url="https://emi.test/rtd/", max_intervals_per_request=2)
        batch = client.fetch_window(t0, t1, poc="ARI1102")
        self.assertEqual(len(http.calls), 2)
        self.assertEqual(http.calls[0].headers[API_KEY_HEADER], "super-secret-key")
        self.assertEqual(http.calls[0].headers["Accept"], "application/json")
        self.assertNotIn("+", urlparse(http.calls[0].url).query)
        q0 = parse_qs(urlparse(http.calls[0].url).query)
        q1 = parse_qs(urlparse(http.calls[1].url).query)
        self.assertEqual(set(q0.keys()), {"$filter"})
        self.assertEqual(q0["$filter"][0], "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:00' and FiveMinuteIntervalNumber ge 1 and FiveMinuteIntervalNumber le 2 and PointOfConnectionCode eq 'ARI1102'")
        self.assertEqual(q1["$filter"][0], "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:00' and FiveMinuteIntervalNumber eq 3 and PointOfConnectionCode eq 'ARI1102'")
        self.assertEqual([(o.timestamp_utc, o.load_kw) for o in batch.observations], [(t0, 7500.0), (t0 + 600, 4000.0)])

    def test_fetch_window_splits_across_nz_midnight_without_double_counting(self):
        t0 = to_epoch_utc(datetime(2026, 12, 6, 10, 50, tzinfo=timezone.utc))
        t1 = to_epoch_utc(datetime(2026, 12, 6, 11, 10, tzinfo=timezone.utc))
        shared_payload = json.dumps([
            {"PointOfConnectionCode": "BEN2201", "FiveMinuteIntervalDatetime": "2026-12-06T23:55:00", "RunDateTime": "2026-12-06T10:54:00Z", "SPDLoadMegawatt": 3.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 10.0},
            {"PointOfConnectionCode": "BEN2201", "FiveMinuteIntervalDatetime": "2026-12-07T00:00:00", "RunDateTime": "2026-12-06T10:59:00Z", "SPDLoadMegawatt": 4.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 12.0},
        ]).encode()
        http = FakeHttpClient(handler=lambda _u, _h: shared_payload)
        client = NzEmiLiveClient(http, "key", base_url="https://emi.test/rtd/")
        batch = client.fetch_window(t0, t1)
        self.assertEqual(len(http.calls), 2)
        f0 = parse_qs(urlparse(http.calls[0].url).query)["$filter"][0]
        f1 = parse_qs(urlparse(http.calls[1].url).query)["$filter"][0]
        self.assertEqual(f0, "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:00' and FiveMinuteIntervalNumber ge 287 and FiveMinuteIntervalNumber le 288")
        self.assertEqual(f1, "FiveMinuteIntervalDatetime eq datetime'2026-12-07T00:00' and FiveMinuteIntervalNumber ge 1 and FiveMinuteIntervalNumber le 2")
        self.assertEqual([(o.timestamp_utc, o.load_kw) for o in batch.observations], [(t0 + 300, 3000.0), (t0 + 600, 4000.0)])

    def test_fetch_window_handles_dst_fallback_half_open_filtering(self):
        t0 = to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc))
        t1 = t0 + 3600
        payload = json.dumps([
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T12:59:00Z", "SPDLoadMegawatt": 2.0, "SPDGenerationMegawatt": 10.0, "DollarsPerMegawattHour": 30.0},
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T13:59:00Z", "SPDLoadMegawatt": 99.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
        ]).encode()
        http = FakeHttpClient(handler=lambda _u, _h: payload)
        client = NzEmiLiveClient(http, "key", base_url="https://emi.test/rtd/")
        batch = client.fetch_window(t0, t1, poc="ARI1102")
        self.assertEqual(len(http.calls), 1)
        flt = parse_qs(urlparse(http.calls[0].url).query)["$filter"][0]
        self.assertIn("FiveMinuteIntervalDatetime eq datetime'2026-04-05T00:00'", flt)
        self.assertIn("FiveMinuteIntervalNumber ge 13 and FiveMinuteIntervalNumber le 48", flt)
        self.assertEqual([(o.timestamp_utc, o.load_kw) for o in batch.observations], [(t0, 2000.0)])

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

        http_500 = FakeHttpClient(handler=_failing(500))
        with self.assertRaises(requests.HTTPError):
            NzEmiLiveClient(http_500, secret, base_url="https://emi.test/rtd/").fetch_window(t0, t0 + 300)
