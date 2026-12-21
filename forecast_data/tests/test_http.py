import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from forecast_data.boundaries.http import (
    DEFAULT_RETRY_STATUSES,
    HttpClient,
    RequestsHttpClient,
    default_retry,
)
from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.sources.base import DataSource


class _ScriptedHandler(BaseHTTPRequestHandler):
    def _respond(self) -> None:
        server: _ScriptedServer = self.server  # type: ignore[assignment]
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

    def do_GET(self) -> None:
        server: _ScriptedServer = self.server  # type: ignore[assignment]
        server.requests.append((self.path, dict(self.headers)))
        self._respond()

    def do_POST(self) -> None:
        server: _ScriptedServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        server.post_requests.append((self.path, dict(self.headers), body))
        self._respond()

    def log_message(self, format: str, *args: object) -> None:
        return


class _ScriptedServer(HTTPServer):
    def __init__(self, responses: list[tuple[int, bytes, tuple[tuple[str, str], ...], float]]) -> None:
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.post_requests: list[tuple[str, dict[str, str], bytes]] = []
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

    def test_thread_local_sessions_pool_sizing_and_concurrent_gets(self) -> None:
        with self.assertRaises(ValueError):
            RequestsHttpClient(pool_connections=0)
        with self.assertRaises(ValueError):
            RequestsHttpClient(pool_maxsize=False)

        class _EchoHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = self.path.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _EchoHandler)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        def _stop_server() -> None:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)

        self.addCleanup(_stop_server)
        base_url = f"http://127.0.0.1:{srv.server_port}"

        barrier = threading.Barrier(4)

        def _worker(idx: int) -> tuple[bytes, int, int, int, int]:
            barrier.wait(timeout=5.0)
            body = client.get(f"{base_url}/item/{idx}")
            s1 = client.current_session
            s2 = client.current_session
            adapter = s1.get_adapter("https://example.com")
            assert isinstance(adapter, HTTPAdapter)
            return body, id(s1), id(s2), int(getattr(adapter, "_pool_connections")), int(getattr(adapter, "_pool_maxsize"))

        with RequestsHttpClient(pool_connections=12, pool_maxsize=20) as client:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_worker, range(4)))
            self.assertEqual(len(results), 4)
            self.assertEqual([r[0] for r in results], [f"/item/{i}".encode() for i in range(4)])
            self.assertTrue(all(r[1] == r[2] for r in results))
            self.assertEqual(len({r[1] for r in results}), 4)
            self.assertTrue(all((r[3], r[4]) == (12, 20) for r in results))
            before_close = client.current_session
        self.assertIsNot(client.current_session, before_close)
        client.close()

    def test_post_sends_form_body_headers_no_retry_and_redacts_secrets(self) -> None:
        srv = _ScriptedServer([(200, b'{"id_token":"tok"}', (), 0.0)])
        self.addCleanup(srv.close_server)
        with RequestsHttpClient(retry=_fast_retry(total=2)) as client:
            body = client.post(
                f"{srv.base_url}/token",
                data={"grant_type": "password", "password": "pw-secret"},
                headers={"Accept": "application/json"},
            )
        self.assertEqual(body, b'{"id_token":"tok"}')
        path, hdrs, raw_body = srv.post_requests[0]
        self.assertEqual(path, "/token")
        self.assertEqual(hdrs["Accept"], "application/json")
        self.assertIn("application/x-www-form-urlencoded", hdrs["Content-Type"])
        self.assertEqual(raw_body, b"grant_type=password&password=pw-secret")
        for status in (401, 503):
            with self.subTest(status=status):
                err_srv = _ScriptedServer([(status, b"bad-body", (), 0.0)])
                self.addCleanup(err_srv.close_server)
                with RequestsHttpClient(retry=_fast_retry(total=2)) as client:
                    with self.assertRaises(requests.HTTPError) as ctx:
                        client.post(
                            f"{err_srv.base_url}/token",
                            data={"password": "pw-secret"},
                            headers={"Authorization": "Bearer hdr-secret"},
                        )
                self.assertEqual((ctx.exception.response.status_code, len(err_srv.post_requests)), (status, 1))
                self.assertNotIn("pw-secret", str(ctx.exception))
                self.assertNotIn("hdr-secret", str(ctx.exception))

    def test_boundary_abcs_cannot_be_instantiated(self) -> None:
        for abc_cls in (HttpClient, ObjectStore, DataSource):
            with self.assertRaises(TypeError):
                abc_cls()  # type: ignore[abstract]
