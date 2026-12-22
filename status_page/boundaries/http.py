from __future__ import annotations

import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Final
from urllib.parse import urlparse

from forecast_common.validation import require_finite_float, require_pos_int

DEFAULT_MAX_RESPONSE_BYTES: Final[int] = 2 * 1024 * 1024
DEFAULT_MAX_ATTEMPTS: Final[int] = 3
DEFAULT_RETRY_DELAY_SECONDS: Final[float] = 1.0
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

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max_bytes = require_pos_int(max_bytes, "max_bytes")
        self._max_attempts = require_pos_int(max_attempts, "max_attempts")
        delay = require_finite_float(retry_delay_seconds, "retry_delay_seconds")
        if delay < 0:
            raise ValueError(f"retry_delay_seconds must be non-negative, got {retry_delay_seconds!r}")
        self._retry_delay_seconds = delay
        self._sleep = sleep
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _fetch_once(self, req: urllib.request.Request, safe_url: str, timeout_seconds: float) -> bytes:
        with self._opener.open(req, timeout=timeout_seconds) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise HttpFetchError(f"Unexpected HTTP {status} from {safe_url}")
            return bytes(resp.read(self._max_bytes + 1))

    def _decode_body(self, raw: bytes, safe_url: str) -> str:
        if len(raw) > self._max_bytes:
            raise HttpFetchError(f"Response from {safe_url} exceeded {self._max_bytes} bytes")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HttpFetchError(f"Invalid UTF-8 response from {safe_url}: {exc}") from exc

    def fetch_text(self, url: str, *, timeout_seconds: float = 10.0) -> str:
        safe_url = validate_loopback_url(url)
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds!r}")
        req = urllib.request.Request(safe_url, headers={"Accept": "application/json"})
        for attempt in range(1, self._max_attempts + 1):
            try:
                raw = self._fetch_once(req, safe_url, timeout_seconds)
                return self._decode_body(raw, safe_url)
            except urllib.error.HTTPError as exc:
                raise HttpFetchError(f"HTTP {exc.code} fetching {safe_url}: {exc.reason}") from exc
            except (urllib.error.URLError, OSError) as exc:
                if attempt >= self._max_attempts:
                    raise HttpFetchError(f"Failed fetching {safe_url}: {exc}") from exc
                if self._retry_delay_seconds > 0:
                    self._sleep(self._retry_delay_seconds * attempt)
        raise HttpFetchError(f"Failed fetching {safe_url}")
