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

    def test_parse_rtd_json_keeps_only_latest_run_per_interval(self):
        payload = [
            {"PointOfConnectionCode": "HLY2201", "FiveMinuteIntervalDatetime": "2026-12-10T01:00:00", "RunDateTime": "2026-12-09T11:59:00Z", "SPDLoadMegawatt": 10.0, "SPDGenerationMegawatt": 5.0, "DollarsPerMegawattHour": 10.0},
            {"PointOfConnectionCode": "HLY2201", "FiveMinuteIntervalDatetime": "2026-12-10T01:00:00", "RunDateTime": "2026-12-09T12:02:25Z", "SPDLoadMegawatt": 20.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 25.0},
            {"PointOfConnectionCode": "HLY2201", "FiveMinuteIntervalDatetime": "2026-12-10T01:00:00", "RunDateTime": "2026-12-09T12:02:25Z", "SPDLoadMegawatt": 2.5, "SPDGenerationMegawatt": 15.0, "DollarsPerMegawattHour": 25.0},
            {"PointOfConnectionCode": "HLY2201", "FiveMinuteIntervalDatetime": "2026-12-10T01:00:00", "RunDateTime": "2026-12-09T12:01:28Z", "SPDLoadMegawatt": 99.0, "SPDGenerationMegawatt": 99.0, "DollarsPerMegawattHour": 99.0},
        ]
        batch = parse_rtd_json(json.dumps(payload))
        self.assertEqual(len(batch.observations), 1)
        self.assertEqual(batch.observations[0].load_kw, 22500.0)
        cov = {c.name: c.value for c in batch.covariates}
        self.assertEqual(cov, {"generation_kw": 15000.0, "price_nzd_per_mwh": 25.0})


class NzEmiLiveClientTest(unittest.TestCase):
    def test_rejects_empty_api_key_invalid_window_and_bad_workers(self):
        with self.assertRaises(NzEmiAuthError):
            NzEmiLiveClient(FakeHttpClient(), "   ")
        client = NzEmiLiveClient(FakeHttpClient(), "key")
        t0 = to_epoch_utc(datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(client.fetch_window(t0, t0).observations, ())
        with self.assertRaises(ValueError):
            client.fetch_window(t0 + 300, t0)
        for bad_workers in (0, -1, True):
            with self.subTest(workers=bad_workers), self.assertRaises(ValueError):
                client.fetch_window(t0, t0 + 300, workers=bad_workers)

    def test_fetch_window_queries_exact_nz_interval_datetimes_with_optional_poc(self):
        t0 = to_epoch_utc(datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc))
        t1 = t0 + 900
        rows_by_dt = {
            "2026-12-06T00:00": [
                {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:00:00", "RunDateTime": "2026-12-05T10:59:00Z", "SPDLoadMegawatt": 2.0, "SPDGenerationMegawatt": 10.0, "DollarsPerMegawattHour": 30.0},
                {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:00:00", "RunDateTime": "2026-12-05T10:59:00Z", "SPDLoadMegawatt": 5.5, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
            ],
            "2026-12-06T00:05": [],
            "2026-12-06T00:10": [
                {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-12-06T00:10:00", "RunDateTime": "2026-12-05T11:09:00Z", "SPDLoadMegawatt": 4.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 25.0},
            ],
        }

        def handler(url: str, _headers: Mapping[str, str] | None) -> bytes:
            flt = parse_qs(urlparse(url).query)["$filter"][0]
            for label, payload in rows_by_dt.items():
                if f"datetime'{label}'" in flt:
                    return json.dumps(payload).encode()
            return b"[]"

        expected_filters = [
            "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:00' and PointOfConnectionCode eq 'ARI1102'",
            "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:05' and PointOfConnectionCode eq 'ARI1102'",
            "FiveMinuteIntervalDatetime eq datetime'2026-12-06T00:10' and PointOfConnectionCode eq 'ARI1102'",
        ]
        for workers in (1, 2):
            with self.subTest(workers=workers):
                http = FakeHttpClient(handler=handler)
                client = NzEmiLiveClient(http, "super-secret-key", base_url="https://emi.test/rtd/")
                batch = client.fetch_window(t0, t1, poc="ARI1102", workers=workers)
                self.assertEqual(len(http.calls), 3)
                self.assertEqual(http.calls[0].headers[API_KEY_HEADER], "super-secret-key")
                self.assertEqual(http.calls[0].headers["Accept"], "application/json")
                self.assertNotIn("+", urlparse(http.calls[0].url).query)
                queries = [parse_qs(urlparse(call.url).query) for call in http.calls]
                self.assertTrue(all(set(q.keys()) == {"$filter"} for q in queries))
                filters = [q["$filter"][0] for q in queries]
                self.assertEqual(sorted(filters), expected_filters)
                self.assertEqual([(o.timestamp_utc, o.load_kw) for o in batch.observations], [(t0, 7500.0), (t0 + 600, 4000.0)])

    def test_fetch_window_spans_nz_midnight_without_double_counting(self):
        t0 = to_epoch_utc(datetime(2026, 12, 6, 10, 50, tzinfo=timezone.utc))
        t1 = to_epoch_utc(datetime(2026, 12, 6, 11, 10, tzinfo=timezone.utc))
        rows_by_dt = {
            "2026-12-06T23:55": [
                {"PointOfConnectionCode": "BEN2201", "FiveMinuteIntervalDatetime": "2026-12-06T23:55:00", "RunDateTime": "2026-12-06T10:54:00Z", "SPDLoadMegawatt": 3.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 10.0},
            ],
            "2026-12-07T00:00": [
                {"PointOfConnectionCode": "BEN2201", "FiveMinuteIntervalDatetime": "2026-12-07T00:00:00", "RunDateTime": "2026-12-06T10:59:00Z", "SPDLoadMegawatt": 4.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 12.0},
            ],
        }

        def handler(url: str, _headers: Mapping[str, str] | None) -> bytes:
            flt = parse_qs(urlparse(url).query)["$filter"][0]
            for label, payload in rows_by_dt.items():
                if f"datetime'{label}'" in flt:
                    return json.dumps(payload).encode()
            return b"[]"

        http = FakeHttpClient(handler=handler)
        client = NzEmiLiveClient(http, "key", base_url="https://emi.test/rtd/")
        batch = client.fetch_window(t0, t1)
        filters = [parse_qs(urlparse(call.url).query)["$filter"][0] for call in http.calls]
        self.assertEqual(filters, [
            "FiveMinuteIntervalDatetime eq datetime'2026-12-06T23:50'",
            "FiveMinuteIntervalDatetime eq datetime'2026-12-06T23:55'",
            "FiveMinuteIntervalDatetime eq datetime'2026-12-07T00:00'",
            "FiveMinuteIntervalDatetime eq datetime'2026-12-07T00:05'",
        ])
        self.assertEqual([(o.timestamp_utc, o.load_kw) for o in batch.observations], [(t0 + 300, 3000.0), (t0 + 600, 4000.0)])

    def test_fetch_window_handles_dst_fallback_single_fold_and_both_folds(self):
        t0 = to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc))
        both_folds_payload = json.dumps([
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T12:59:00Z", "SPDLoadMegawatt": 2.0, "SPDGenerationMegawatt": 10.0, "DollarsPerMegawattHour": 30.0},
            {"PointOfConnectionCode": "ARI1102", "FiveMinuteIntervalDatetime": "2026-04-05T02:00:00", "RunDateTime": "2026-04-04T13:59:00Z", "SPDLoadMegawatt": 99.0, "SPDGenerationMegawatt": 0.0, "DollarsPerMegawattHour": 30.0},
        ]).encode()

        def handler(url: str, _headers: Mapping[str, str] | None) -> bytes:
            flt = parse_qs(urlparse(url).query)["$filter"][0]
            return both_folds_payload if "datetime'2026-04-05T02:00'" in flt else b"[]"

        http_single = FakeHttpClient(handler=handler)
        single = NzEmiLiveClient(http_single, "key", base_url="https://emi.test/rtd/").fetch_window(t0, t0 + 300, poc="ARI1102")
        self.assertEqual(len(http_single.calls), 1)
        self.assertEqual(
            parse_qs(urlparse(http_single.calls[0].url).query)["$filter"][0],
            "FiveMinuteIntervalDatetime eq datetime'2026-04-05T02:00' and PointOfConnectionCode eq 'ARI1102'",
        )
        self.assertEqual([(o.timestamp_utc, o.load_kw) for o in single.observations], [(t0, 2000.0)])

        http_both = FakeHttpClient(handler=handler)
        both = NzEmiLiveClient(http_both, "key", base_url="https://emi.test/rtd/").fetch_window(t0, t0 + 3900, poc="ARI1102")
        self.assertEqual(len(http_both.calls), 12)
        self.assertEqual(
            [(o.timestamp_utc, o.load_kw) for o in both.observations],
            [(t0, 2000.0), (t0 + 3600, 99000.0)],
        )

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
