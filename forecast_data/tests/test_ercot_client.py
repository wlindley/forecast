from __future__ import annotations

import json
import threading
import unittest
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor

import requests

from forecast_data.models import Quality
from forecast_data.sources.ercot_client import (
    DEFAULT_TOKEN_URL,
    ErcotClient,
    ErcotTokenProvider,
)
from forecast_data.sources.ercot_common import ErcotAuthError, ErcotCredentials
from forecast_data.tests.fakes import FakeHttpClient, make_http_error

_CREDS = ErcotCredentials("user@example.com", "top-secret-pw", "sub-secret-key")
_FIELDS = [{"name": n} for n in ("AGCExecTime", "DSTFlag", "AGCExecTimeUTC", "SystemDemand", "ESRChargingMW")]


class _MonotonicTimer:

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now += seconds


def _esr_page(total_pages: int, current_page: int, rows: list[list[object]]) -> bytes:
    return json.dumps({
        "_meta": {"totalRecords": len(rows), "pageSize": 1, "totalPages": total_pages, "currentPage": current_page},
        "fields": _FIELDS,
        "data": rows,
    }).encode("utf-8")


def _tok_body(token: str, expires_in: str = "3600") -> bytes:
    return json.dumps({"id_token": token, "expires_in": expires_in}).encode("utf-8")


class ErcotClientTest(unittest.TestCase):
    def test_token_caching_proactive_refresh_transient_retry_and_redaction(self) -> None:
        clk = _MonotonicTimer()
        posts: list[bytes | Exception] = [make_http_error(503, DEFAULT_TOKEN_URL), _tok_body("tok-1", "1000"), _tok_body("tok-2", "1000")]

        def post_handler(_url: str, _data: object, _hdrs: Mapping[str, str]) -> bytes:
            item = posts.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        http = FakeHttpClient(post_handler=post_handler)
        provider = ErcotTokenProvider(http, _CREDS, refresh_margin_s=300.0, monotonic=clk.monotonic)
        self.assertEqual(provider.get_token(), "tok-1")
        self.assertEqual(provider.get_token(), "tok-1")
        self.assertEqual(len(http.post_calls), 2)
        clk.now += 701.0
        self.assertEqual(provider.get_token(), "tok-2")
        self.assertEqual(len(http.post_calls), 3)

        outage_http = FakeHttpClient(post_routes={DEFAULT_TOKEN_URL: make_http_error(503, DEFAULT_TOKEN_URL)})
        with self.assertRaises(requests.HTTPError):
            ErcotTokenProvider(outage_http, _CREDS, monotonic=clk.monotonic).get_token()
        self.assertEqual(len(outage_http.post_calls), 2)

        for status in (400, 401, 403):
            with self.subTest(status=status):
                bad_http = FakeHttpClient(post_routes={DEFAULT_TOKEN_URL: make_http_error(status, DEFAULT_TOKEN_URL)})
                bad_prov = ErcotTokenProvider(bad_http, _CREDS, monotonic=clk.monotonic)
                with self.assertRaises(ErcotAuthError) as ctx:
                    bad_prov.get_token()
                self.assertEqual(len(bad_http.post_calls), 1)
                for secret in ("user@example.com", "top-secret-pw", "sub-secret-key"):
                    self.assertNotIn(secret, str(ctx.exception))

    def test_pagination_sends_both_auth_headers_on_every_page_and_paces_requests(self) -> None:
        clk = _MonotonicTimer()
        pages = {
            "page=1": _esr_page(3, 1, [["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 40.0, 1.0]]),
            "page=2": _esr_page(3, 2, [["2025-06-01T07:00:08", False, "2025-06-01T12:00:08Z", 42.0, 3.0]]),
            "page=3": _esr_page(3, 3, [["2025-06-01T07:00:12", False, "2025-06-01T12:00:12Z", 44.0, 2.0]]),
        }

        def get_handler(url: str, _hdrs: Mapping[str, str] | None) -> bytes:
            for key, body in pages.items():
                if key in url:
                    return body
            raise make_http_error(404, url)

        http = FakeHttpClient(handler=get_handler, post_routes={DEFAULT_TOKEN_URL: _tok_body("tok-pg")})
        client = ErcotClient(http, _CREDS, min_request_interval_s=2.1, monotonic=clk.monotonic, sleep=clk.sleep)
        batch = client.fetch_window("2025-06-01T07:00:00", "2025-06-01T07:05:00", quality=Quality.RECONCILED)
        self.assertEqual(batch.sample_count, 3)
        self.assertEqual(len(http.calls), 3)
        for call in http.calls:
            self.assertEqual(call.headers["Authorization"], "Bearer tok-pg")
            self.assertEqual(call.headers["Ocp-Apim-Subscription-Key"], "sub-secret-key")
        self.assertEqual(len(clk.sleeps), 2)
        for s in clk.sleeps:
            self.assertAlmostEqual(s, 2.1)

    def test_401_refreshes_once_and_empty_page(self) -> None:
        clk = _MonotonicTimer()
        tokens = [_tok_body("tok-old"), _tok_body("tok-new")]
        seen = {"p2": 0}

        def get_handler(url: str, hdrs: Mapping[str, str] | None) -> bytes:
            if "page=1" in url:
                return _esr_page(2, 1, [["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 40.0, 1.0]])
            seen["p2"] += 1
            if hdrs and hdrs.get("Authorization") == "Bearer tok-old":
                raise make_http_error(401, url)
            return _esr_page(2, 2, [["2025-06-01T07:00:08", False, "2025-06-01T12:00:08Z", 42.0, 1.0]])

        http = FakeHttpClient(handler=get_handler, post_handler=lambda _u, _d, _h: tokens.pop(0))
        client = ErcotClient(http, _CREDS, min_request_interval_s=0.0, monotonic=clk.monotonic, sleep=clk.sleep)
        self.assertEqual(client.fetch_window("a", "b", quality=Quality.LIVE).sample_count, 2)
        self.assertEqual(seen["p2"], 2)

        empty_http = FakeHttpClient(
            handler=lambda _u, _h: _esr_page(0, 1, []),
            post_routes={DEFAULT_TOKEN_URL: _tok_body("tok-empty")},
        )
        ec = ErcotClient(empty_http, _CREDS, min_request_interval_s=0.0, monotonic=clk.monotonic, sleep=clk.sleep)
        self.assertEqual(ec.fetch_window("a", "b", quality=Quality.RECONCILED).observations, ())

    @staticmethod
    def _make_get_handler(resp: bytes | Exception) -> Callable[[str, Mapping[str, str] | None], bytes]:
        def _handle(_url: str, _hdrs: Mapping[str, str] | None) -> bytes:
            if isinstance(resp, Exception):
                raise resp
            return resp
        return _handle

    def test_403_no_retry_html_block_and_page_cap(self) -> None:
        clk = _MonotonicTimer()
        for label, resp, expected_exc in (
            ("403", make_http_error(403), ErcotAuthError),
            ("html", b"<!DOCTYPE html><html>Incapsula secret-html</html>", ErcotAuthError),
            ("cap", _esr_page(5, 1, [["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 40.0, 1.0]]), RuntimeError),
        ):
            with self.subTest(case=label):
                h = FakeHttpClient(
                    handler=self._make_get_handler(resp),
                    post_routes={DEFAULT_TOKEN_URL: _tok_body("tok-x")},
                )
                c = ErcotClient(h, _CREDS, max_pages=2, min_request_interval_s=0.0, monotonic=clk.monotonic, sleep=clk.sleep)
                with self.assertRaises(expected_exc) as err:
                    c.fetch_window("a", "b", quality=Quality.LIVE)
                self.assertEqual(len(h.calls), 1)
                self.assertNotIn("secret-html", str(err.exception))

    def test_concurrent_token_refresh_serializes_cleanly(self) -> None:
        clk = _MonotonicTimer()
        http = FakeHttpClient(
            handler=lambda _u, _h: _esr_page(1, 1, [["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 40.0, 1.0]]),
            post_routes={DEFAULT_TOKEN_URL: _tok_body("tok-shared")},
        )
        client = ErcotClient(http, _CREDS, min_request_interval_s=1.0, monotonic=clk.monotonic, sleep=clk.sleep)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: client.fetch_window("a", "b", quality=Quality.LIVE).sample_count, range(4)))
        self.assertEqual(results, [1, 1, 1, 1])
        self.assertEqual(len(http.post_calls), 1)
        self.assertEqual(len(clk.sleeps), 3)


if __name__ == "__main__":
    unittest.main()
