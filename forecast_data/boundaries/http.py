from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Mapping

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from forecast_common.validation import require_pos_int

DEFAULT_USER_AGENT = "forecast-data/0.1 (+https://github.com/wlindley/forecast)"
DEFAULT_RETRY_STATUSES = (429, 500, 502, 503, 504)
DEFAULT_POOL_CONNECTIONS = 16
DEFAULT_POOL_MAXSIZE = 16


def default_retry() -> Retry:
    return Retry(
        total=3,
        backoff_factor=1.0,
        backoff_max=30.0,
        status_forcelist=DEFAULT_RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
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

    @abstractmethod
    def post(
        self,
        url: str,
        *,
        data: Mapping[str, str] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes: ...


class RequestsHttpClient(HttpClient):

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
        self._pool_connections = require_pos_int(pool_connections, "pool_connections")
        self._pool_maxsize = require_pos_int(pool_maxsize, "pool_maxsize")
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

    def post(
        self,
        url: str,
        *,
        data: Mapping[str, str] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        resp = self.current_session.post(url, data=data, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return resp.content

    def close(self) -> None:
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
            self._local = threading.local()
        for session in sessions:
            session.close()

    def __enter__(self) -> RequestsHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
