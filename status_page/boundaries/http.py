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
    pass


def validate_loopback_url(url: str) -> str:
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

    @abstractmethod
    def fetch_text(self, url: str, *, timeout_seconds: float = 10.0) -> str:
        pass


class UrllibHttpFetcher(HttpFetcher):

    def __init__(self, *, max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES) -> None:
        self._max_bytes = require_pos_int(max_bytes, "max_bytes")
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
