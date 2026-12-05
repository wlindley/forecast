import unittest
import urllib.error
from urllib.request import Request

from forecast_data.boundaries.http import (
    HttpClient, HttpError, HttpResponse, RetryPolicy, UrllibHttpClient,
)
from forecast_data.tests.fakes import FakeClock


class _ScriptedOpener:
    """Hand-written transport fake returning queued responses or raising errors."""

    def __init__(self, outcomes: list[HttpResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[tuple[Request, float]] = []

    def __call__(self, req: Request, timeout_s: float) -> HttpResponse:
        self.requests.append((req, timeout_s))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class HttpTypesTest(unittest.TestCase):
    def test_response_text_and_case_insensitive_header_lookup(self):
        resp = HttpResponse(200, b"hello", (("Content-Type", "text/plain"),))
        self.assertEqual(resp.text, "hello")
        self.assertEqual(resp.header("content-type"), "text/plain")
        self.assertIsNone(resp.header("X-Missing"))

    def test_http_error_carries_context(self):
        err = HttpError("https://example.test/x", 401, "HTTP 401", b"denied")
        self.assertEqual((err.url, err.status, err.body), ("https://example.test/x", 401, b"denied"))

    def test_retry_policy_validation_and_capped_backoff(self):
        policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, max_delay_s=5.0)
        self.assertEqual([policy.delay_for(a) for a in (1, 2, 3, 4)], [1.0, 2.0, 4.0, 5.0])
        self.assertEqual(policy.delay_for(1, retry_after_s=3.5), 3.5)
        self.assertEqual(policy.delay_for(1, retry_after_s=99.0), 5.0)
        self.assertTrue(policy.should_retry_status(429))
        self.assertFalse(policy.should_retry_status(401))
        for bad in ({"max_attempts": 0}, {"base_delay_s": -1.0}, {"base_delay_s": 5.0, "max_delay_s": 2.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryPolicy(**bad)


class UrllibHttpClientTest(unittest.TestCase):
    def test_get_forwards_api_key_header_and_default_user_agent(self):
        opener = _ScriptedOpener([HttpResponse(200, b'{"ok":true}')])
        client = UrllibHttpClient(clock=FakeClock(), opener=opener)
        self.assertIsInstance(client, HttpClient)
        resp = client.get("https://api.example/rtd", headers={"Ocp-Apim-Subscription-Key": "secret-k"}, timeout_s=12.0)
        self.assertEqual((resp.status, resp.text), (200, '{"ok":true}'))
        req, timeout = opener.requests[0]
        self.assertEqual((req.get_header("Ocp-apim-subscription-key"), timeout), ("secret-k", 12.0))
        self.assertIn("forecast-data", req.get_header("User-agent"))

    def test_retries_429_5xx_and_timeouts_using_clock(self):
        clock = FakeClock()
        opener = _ScriptedOpener([
            HttpResponse(429, b"slow down", (("Retry-After", "3"),)),
            HttpResponse(503, b"unavailable", (("Retry-After", "not-a-number"),)),
            TimeoutError("read timed out"),
            HttpResponse(200, b"recovered"),
        ])
        client = UrllibHttpClient(clock=clock, retry=RetryPolicy(max_attempts=4, base_delay_s=1.0), opener=opener)
        self.assertEqual(client.get("https://api.example/data").body, b"recovered")
        self.assertEqual(clock.sleeps, [3.0, 2.0, 4.0])

    def test_no_retry_on_client_errors_and_secret_not_leaked(self):
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                clock = FakeClock()
                opener = _ScriptedOpener([HttpResponse(status, b"denied")])
                client = UrllibHttpClient(clock=clock, retry=RetryPolicy(max_attempts=3), opener=opener)
                with self.assertRaises(HttpError) as ctx:
                    client.get("https://api.example/rtd", headers={"Ocp-Apim-Subscription-Key": "top-secret"})
                self.assertEqual((ctx.exception.status, clock.sleeps, len(opener.requests)), (status, [], 1))
                self.assertNotIn("top-secret", str(ctx.exception))

    def test_exhausted_retries_raise_http_error_for_status_and_network_error(self):
        clock = FakeClock()
        opener = _ScriptedOpener([HttpResponse(502, b"gw"), HttpResponse(502, b"gw")])
        client = UrllibHttpClient(clock=clock, retry=RetryPolicy(max_attempts=2, base_delay_s=0.5), opener=opener)
        with self.assertRaises(HttpError) as ctx:
            client.get("https://api.example/x")
        self.assertEqual((ctx.exception.status, clock.sleeps), (502, [0.5]))

        clock2 = FakeClock()
        opener2 = _ScriptedOpener([urllib.error.URLError("dns"), urllib.error.URLError("dns")])
        client2 = UrllibHttpClient(clock=clock2, retry=RetryPolicy(max_attempts=2, base_delay_s=0.5), opener=opener2)
        with self.assertRaises(HttpError) as ctx2:
            client2.get("https://api.example/y")
        self.assertEqual((ctx2.exception.status, clock2.sleeps), (None, [0.5]))
