"""HTTP boundary protocol and stdlib `urllib` client with exponential retry.

User docs:
    Construct `UrllibHttpClient(clock=SystemClock(), retry=RetryPolicy())` and
    call `.get(url, headers=..., timeout_s=...)` to receive an `HttpResponse`.
    Transient failures (429, 5xx, timeouts, network errors) retry with capped
    exponential backoff; non-retryable 4xx responses fail immediately with
    `HttpError`.

Maintainer docs:
    Depends only on `boundaries.clock` and Python stdlib. Transport I/O is
    isolated behind the injectable `opener` callable so tests exercise retry,
    backoff, `Retry-After`, and header merging without sockets or mocks.
    Request headers (e.g. API keys) are never interpolated into `HttpError`.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, runtime_checkable

from forecast_data.boundaries.clock import Clock, SystemClock

DEFAULT_USER_AGENT = "forecast-data/0.1 (+https://github.com/wlindley/forecast)"
DEFAULT_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    headers: tuple[tuple[str, str], ...] = ()

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")

    def header(self, name: str) -> str | None:
        target = name.lower()
        for key, value in self.headers:
            if key.lower() == target:
                return value
        return None


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str, body: bytes = b"") -> None:
        super().__init__(message)
        self.url, self.status, self.body = url, status, body


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    retry_statuses: frozenset[int] = DEFAULT_RETRY_STATUSES

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < self.base_delay_s:
            raise ValueError("Require 0 <= base_delay_s <= max_delay_s")

    def should_retry_status(self, status: int) -> bool:
        return status in self.retry_statuses

    def delay_for(self, attempt: int, retry_after_s: float | None = None) -> float:
        exp_delay = self.base_delay_s * (2 ** (attempt - 1))
        # Cap even server-supplied Retry-After so a buggy peer cannot stall a worker.
        return min(self.max_delay_s, max(exp_delay, retry_after_s or 0.0))


@runtime_checkable
class HttpClient(Protocol):
    def get(self, url: str, *, headers: Mapping[str, str] | None = None,
            timeout_s: float = 30.0) -> HttpResponse: ...


Opener = Callable[[urllib.request.Request, float], HttpResponse]


def _urllib_open(req: urllib.request.Request, timeout_s: float) -> HttpResponse:
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return HttpResponse(resp.status, resp.read(), tuple(resp.headers.items()))
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        hdrs = tuple(exc.headers.items()) if exc.headers else ()
        return HttpResponse(exc.code, body, hdrs)


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


class UrllibHttpClient:
    def __init__(self, *, clock: Clock | None = None, retry: RetryPolicy | None = None,
                 default_headers: Mapping[str, str] | None = None, opener: Opener | None = None) -> None:
        self._clock, self._retry = clock or SystemClock(), retry or RetryPolicy()
        self._default_headers = {"User-Agent": DEFAULT_USER_AGENT, **(default_headers or {})}
        self._opener = opener or _urllib_open

    def get(self, url: str, *, headers: Mapping[str, str] | None = None,
            timeout_s: float = 30.0) -> HttpResponse:
        req = urllib.request.Request(url, headers={**self._default_headers, **(headers or {})}, method="GET")
        for attempt in range(1, self._retry.max_attempts + 1):
            try:
                resp = self._opener(req, timeout_s)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == self._retry.max_attempts:
                    raise HttpError(url, None, f"Network error for {url}: {exc}") from exc
                self._clock.sleep(self._retry.delay_for(attempt))
                continue
            if 200 <= resp.status < 300:
                return resp
            if self._retry.should_retry_status(resp.status) and attempt < self._retry.max_attempts:
                self._clock.sleep(self._retry.delay_for(attempt, _parse_retry_after(resp.header("Retry-After"))))
                continue
            raise HttpError(url, resp.status, f"HTTP {resp.status} for {url}", resp.body)
        raise AssertionError("unreachable")  # pragma: no cover
