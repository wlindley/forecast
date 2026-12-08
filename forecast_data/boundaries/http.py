"""HTTP boundary ABC and thread-safe `requests` adapter with built-in retry.

User docs:
    Construct `RequestsHttpClient()` and call `.get(url, headers=..., timeout_s=...)`
    to fetch response bytes safely from one or more worker threads. Transient
    failures (429, 5xx, timeouts, network errors) are retried by
    `urllib3.util.retry.Retry` with exponential backoff and `Retry-After`
    support; HTTP and transport failures raise standard `requests.HTTPError` /
    `requests.RequestException`.

Maintainer docs:
    Leaf module in `forecast_data.boundaries`. `HttpClient` is a single-method
    ABC so unit-test fakes stay minimal. `requests.Session` is not
    documented as thread-safe, so `RequestsHttpClient` lazily creates one
    `requests.Session` per thread via `threading.local()` with configurable
    `HTTPAdapter` pool sizing, tracking all sessions so `close()` releases
    every worker's sockets cleanly.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Mapping

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_USER_AGENT = "forecast-data/0.1 (+https://github.com/wlindley/forecast)"
DEFAULT_RETRY_STATUSES = (429, 500, 502, 503, 504)
DEFAULT_POOL_CONNECTIONS = 16
DEFAULT_POOL_MAXSIZE = 16


def _validate_pool_size(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def default_retry() -> Retry:
    """Default `urllib3.Retry` policy for transient GET failures."""
    return Retry(
        total=3,
        backoff_factor=1.0,
        backoff_max=30.0,
        status_forcelist=DEFAULT_RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        # Return exhausted status responses so raise_for_status() raises requests.HTTPError.
        raise_on_status=False,
    )


class HttpClient(ABC):
    @abstractmethod
    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes: ...


class RequestsHttpClient(HttpClient):
    """Thread-safe `requests.Session` wrapper implementing `HttpClient`."""

    def __init__(
        self,
        *,
        retry: Retry | None = None,
        default_headers: Mapping[str, str] | None = None,
        pool_connections: int = DEFAULT_POOL_CONNECTIONS,
        pool_maxsize: int = DEFAULT_POOL_MAXSIZE,
    ) -> None:
        self._retry = retry
        self._headers: dict[str, str] = {"User-Agent": DEFAULT_USER_AGENT}
        if default_headers:
            self._headers.update(default_headers)
        self._pool_connections = _validate_pool_size(pool_connections, "pool_connections")
        self._pool_maxsize = _validate_pool_size(pool_maxsize, "pool_maxsize")
        self._local = threading.local()
        self._lock = threading.Lock()
        self._sessions: list[requests.Session] = []

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update(self._headers)
        adapter = HTTPAdapter(
            pool_connections=self._pool_connections,
            pool_maxsize=self._pool_maxsize,
            max_retries=default_retry() if self._retry is None else self._retry,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    @property
    def current_session(self) -> requests.Session:
        """Return (or lazily construct) the calling thread's `requests.Session`."""
        local = self._local
        session: requests.Session | None = getattr(local, "session", None)
        if session is not None:
            return session
        session = self._build_session()
        with self._lock:
            self._sessions.append(session)
        local.session = session
        return session

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        resp = self.current_session.get(url, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return resp.content

    def close(self) -> None:
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
            # Replace threading.local so closed sessions are never reused on any thread.
            self._local = threading.local()
        for session in sessions:
            session.close()

    def __enter__(self) -> RequestsHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
