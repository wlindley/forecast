"""Hand-written boundary fakes for forecast_data tests (no mocking frameworks).

User docs:
    Import `FakeClock` and `FakeHttpClient` in unit tests to control UTC time
    and external HTTP responses deterministically without network I/O.

Maintainer docs:
    Keep fakes minimal and faithful to their corresponding protocols in
    `forecast_data.boundaries`.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests


class FakeClock:
    """Minimal deterministic `Clock` fake for unit tests."""

    def __init__(self, start_utc: datetime | None = None) -> None:
        if start_utc is None:
            start_utc = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
        if start_utc.tzinfo is None or start_utc.utcoffset() is None:
            raise ValueError("start_utc must be timezone-aware")
        self._now = start_utc.astimezone(timezone.utc)

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"advance seconds must be >= 0, got {seconds!r}")
        self._now += timedelta(seconds=seconds)


@dataclass(frozen=True)
class RecordedHttpGet:
    url: str
    headers: dict[str, str]
    timeout_s: float


def make_http_error(status_code: int, url: str = "https://example.invalid") -> requests.HTTPError:
    """Build a realistic `requests.HTTPError` with an attached status code."""
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    return requests.HTTPError(f"{status_code} Client Error for url: {url}", response=resp)


class FakeHttpClient:
    """Minimal deterministic `HttpClient` fake backed by a route map or handler."""

    def __init__(
        self,
        routes: Mapping[str, bytes | Exception] | None = None,
        *,
        handler: Callable[[str, Mapping[str, str] | None], bytes] | None = None,
    ) -> None:
        self._routes: dict[str, bytes | Exception] = dict(routes or {})
        self._handler = handler
        self.calls: list[RecordedHttpGet] = []

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        hdrs = dict(headers) if headers else {}
        self.calls.append(RecordedHttpGet(url=url, headers=hdrs, timeout_s=timeout_s))
        if self._handler is not None:
            return self._handler(url, hdrs)
        if url not in self._routes:
            raise make_http_error(404, url)
        result = self._routes[url]
        if isinstance(result, Exception):
            raise result
        return result
