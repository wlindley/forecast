import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
from urllib3.util.retry import Retry

from forecast_data.boundaries.http import (
    DEFAULT_RETRY_STATUSES,
    HttpClient,
    RequestsHttpClient,
    default_retry,
)


class _ScriptedHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server: _ScriptedServer = self.server  # type: ignore[assignment]
        server.requests.append((self.path, dict(self.headers)))
        status, body, headers, delay_s = server.responses.pop(0)
        if delay_s:
            time.sleep(delay_s)
        try:
            self.send_response(status)
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, format: str, *args: object) -> None:
        return


class _ScriptedServer(HTTPServer):
    def __init__(self, responses: list[tuple[int, bytes, tuple[tuple[str, str], ...], float]]) -> None:
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, str]]] = []
        self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def close_server(self) -> None:
        self.shutdown()
        self.server_close()
        self._thread.join(timeout=2.0)


def _fast_retry(total: int = 2) -> Retry:
    return Retry(
        total=total,
        backoff_factor=0.0,
        status_forcelist=DEFAULT_RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )


class RequestsHttpClientTest(unittest.TestCase):
    def test_default_retry_configures_expected_policy(self) -> None:
        retry = default_retry()
        self.assertEqual((retry.total, retry.backoff_factor, retry.backoff_max), (3, 1.0, 30.0))
        self.assertEqual(tuple(retry.status_forcelist), DEFAULT_RETRY_STATUSES)
        self.assertEqual(retry.allowed_methods, frozenset({"GET"}))
        self.assertTrue(retry.respect_retry_after_header)
        self.assertFalse(retry.raise_on_status)

    def test_get_forwards_api_key_header_and_default_user_agent(self) -> None:
        srv = _ScriptedServer([(200, b'{"ok":true}', (), 0.0)])
        self.addCleanup(srv.close_server)
        with RequestsHttpClient(default_headers={"X-App": "forecast"}) as client:
            self.assertIsInstance(client, HttpClient)
            body = client.get(f"{srv.base_url}/rtd", headers={"Ocp-Apim-Subscription-Key": "secret-k"})
        self.assertEqual(body, b'{"ok":true}')
        path, hdrs = srv.requests[0]
        self.assertEqual((path, hdrs["Ocp-Apim-Subscription-Key"], hdrs["X-App"]), ("/rtd", "secret-k", "forecast"))
        self.assertIn("forecast-data", hdrs["User-Agent"])

    def test_retries_429_and_5xx_then_returns_body(self) -> None:
        srv = _ScriptedServer([
            (429, b"slow down", (("Retry-After", "0"),), 0.0),
            (503, b"unavailable", (), 0.0),
            (200, b"recovered", (), 0.0),
        ])
        self.addCleanup(srv.close_server)
        with RequestsHttpClient(retry=_fast_retry(total=2)) as client:
            self.assertEqual(client.get(f"{srv.base_url}/data"), b"recovered")
        self.assertEqual(len(srv.requests), 3)

    def test_no_retry_on_client_errors_and_secret_not_leaked(self) -> None:
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                srv = _ScriptedServer([(status, b"denied", (), 0.0)])
                self.addCleanup(srv.close_server)
                with RequestsHttpClient(retry=_fast_retry(total=2)) as client:
                    with self.assertRaises(requests.HTTPError) as ctx:
                        client.get(f"{srv.base_url}/rtd", headers={"Ocp-Apim-Subscription-Key": "top-secret"})
                self.assertEqual((ctx.exception.response.status_code, len(srv.requests)), (status, 1))
                self.assertNotIn("top-secret", str(ctx.exception))

    def test_exhausted_retries_and_timeout_raise_requests_errors(self) -> None:
        srv = _ScriptedServer([(502, b"gw", (), 0.0), (502, b"gw", (), 0.0)])
        self.addCleanup(srv.close_server)
        with RequestsHttpClient(retry=_fast_retry(total=1)) as client:
            with self.assertRaises(requests.HTTPError) as ctx:
                client.get(f"{srv.base_url}/x")
        self.assertEqual((ctx.exception.response.status_code, len(srv.requests)), (502, 2))

        slow = _ScriptedServer([(200, b"late", (), 0.15)])
        self.addCleanup(slow.close_server)
        with RequestsHttpClient(retry=_fast_retry(total=0)) as client:
            with self.assertRaises(requests.RequestException):
                client.get(f"{slow.base_url}/slow", timeout_s=0.03)
