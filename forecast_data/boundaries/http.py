"""HTTP boundary protocol and thin `requests` adapter with built-in retry.

User docs:
    Construct `RequestsHttpClient()` and call `.get(url, headers=..., timeout_s=...)`
    to fetch response bytes. Transient failures (429, 5xx, timeouts, network errors)
    are retried by `urllib3.util.retry.Retry` with exponential backoff and
    `Retry-After` support; HTTP and transport failures raise standard
    `requests.HTTPError` / `requests.RequestException`.

Maintainer docs:
    Leaf module in `forecast_data.boundaries`. `HttpClient` is a single-method
    protocol so unit-test fakes stay minimal, and `RequestsHttpClient` delegates
    connection pooling, retries, backoff, and error types directly to `requests`
    and `urllib3`.
"""
from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_USER_AGENT = "forecast-data/0.1 (+https://github.com/wlindley/forecast)"
DEFAULT_RETRY_STATUSES = (429, 500, 502, 503, 504)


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


@runtime_checkable
class HttpClient(Protocol):
    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes: ...


class RequestsHttpClient:
    """Thin `requests.Session` wrapper implementing `HttpClient`."""

    def __init__(
        self,
        *,
        retry: Retry | None = None,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._session = requests.Session()
        self._session.headers["User-Agent"] = DEFAULT_USER_AGENT
        if default_headers:
            self._session.headers.update(default_headers)
        adapter = HTTPAdapter(max_retries=default_retry() if retry is None else retry)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        resp = self._session.get(url, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return resp.content

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> RequestsHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
