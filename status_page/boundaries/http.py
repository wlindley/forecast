"""Loopback-only HTTP fetch boundary ABC and stdlib `urllib` implementation.

User docs:
    Import `HttpFetcher`, `HttpFetchError`, `UrllibHttpFetcher`, and
    `validate_loopback_url` from `status_page.boundaries` to fetch locally
    served external section snapshots (e.g., `http://127.0.0.1:8080/api/snapshots/*`).

Maintainer docs:
    Leaf boundary module of `status_page` (stdlib-only, plus
    `forecast_common.validation`). `UrllibHttpFetcher` explicitly disables
    environment HTTP proxies (`ProxyHandler({})`), restricts URLs to plain
    loopback HTTP (`127.0.0.1`, `localhost`, `::1`), and bounds response size.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Final
from urllib.parse import urlparse

from forecast_common.validation import require_pos_int

DEFAULT_MAX_RESPONSE_BYTES: Final[int] = 2 * 1024 * 1024
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})


class HttpFetchError(RuntimeError):
    """Raised when fetching a local HTTP snapshot fails or exceeds bounds."""


def validate_loopback_url(url: str) -> str:
    """Validate that `url` is a plain `http://` URL targeting a loopback host."""
    if not isinstance(url, str) or not url or any(ch.isspace() for ch in url):
        raise ValueError(f"Invalid loopback URL: {url!r}")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in _LOOPBACK_HOSTS:
        raise ValueError(f"URL must use http:// on a loopback host, got {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Loopback URL must not embed credentials: {url!r}")
    return url


class HttpFetcher(ABC):
    """Abstract boundary for fetching UTF-8 text over local HTTP."""

    @abstractmethod
    def fetch_text(self, url: str, *, timeout_seconds: float = 10.0) -> str:
        """Fetch and decode the UTF-8 response body from `url`."""


class UrllibHttpFetcher(HttpFetcher):
    """Stdlib `urllib` `HttpFetcher` restricted to loopback hosts with a size cap."""

    def __init__(self, *, max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES) -> None:
        self._max_bytes = require_pos_int(max_bytes, "max_bytes")
        # Disable ProxyHandler so HTTP_PROXY env vars cannot redirect loopback calls.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_text(self, url: str, *, timeout_seconds: float = 10.0) -> str:
        safe_url = validate_loopback_url(url)
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds!r}")
        req = urllib.request.Request(safe_url, headers={"Accept": "application/json"})
        try:
            with self._opener.open(req, timeout=timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise HttpFetchError(f"Unexpected HTTP {status} from {safe_url}")
                raw = resp.read(self._max_bytes + 1)
        except urllib.error.HTTPError as exc:
            raise HttpFetchError(f"HTTP {exc.code} fetching {safe_url}: {exc.reason}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise HttpFetchError(f"Failed fetching {safe_url}: {exc}") from exc
        if len(raw) > self._max_bytes:
            raise HttpFetchError(f"Response from {safe_url} exceeded {self._max_bytes} bytes")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HttpFetchError(f"Invalid UTF-8 response from {safe_url}: {exc}") from exc
