from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from urllib.parse import urlencode

import requests

from forecast_common.validation import require_pos_int
from forecast_data.boundaries.http import HttpClient
from forecast_data.models import Quality
from forecast_data.sources.ercot_common import (
    ErcotAuthError,
    ErcotBatch,
    ErcotCredentials,
    ErcotIntervalAccumulator,
)

DEFAULT_TOKEN_URL = (
    "https://ercotb2c.b2clogin.com/ercotb2c.onmicrosoft.com/"
    "B2C_1_PUBAPI-ROPC-FLOW/oauth2/v2.0/token"
)
DEFAULT_CLIENT_ID = "fec253ea-0d06-4272-a5e6-b478baeecd70"
DEFAULT_SCOPE = "openid fec253ea-0d06-4272-a5e6-b478baeecd70 offline_access"
DEFAULT_API_BASE_URL = "https://api.ercot.com/api/public-data"
ESR_ENDPOINT_PATH = "/rptesr-m/4_sec_esr_charging_mw"
DEFAULT_PAGE_SIZE = 100_000
MAX_PAGES = 500
DEFAULT_MIN_REQUEST_INTERVAL_S = 2.1
DEFAULT_TOKEN_REFRESH_MARGIN_S = 300.0
_TRANSIENT_TOKEN_STATUSES = (502, 503, 504)


def _http_status(exc: requests.HTTPError) -> int | None:
    return exc.response.status_code if exc.response is not None else None


def _is_html_block(raw: bytes) -> bool:
    head = raw.lstrip()[:64].lower()
    return head.startswith((b"<!doctype html", b"<html")) or b"incapsula" in head


def _decode_json_object(raw: bytes, label: str) -> Mapping[str, object]:
    if _is_html_block(raw):
        raise ErcotAuthError(
            f"{label} returned an HTML block page; verify US IP access and subscription key."
        )
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"{label} returned invalid JSON") from None
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} returned non-object JSON")
    return payload


def _parse_expires_in(raw_value: object) -> float:
    default_ttl = 3600.0
    if raw_value is None or isinstance(raw_value, bool):
        return default_ttl
    try:
        parsed = float(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default_ttl
    return parsed if (math.isfinite(parsed) and parsed > 0) else default_ttl


def _parse_total_pages(payload: Mapping[str, object]) -> int:
    meta = payload.get("_meta")
    if not isinstance(meta, Mapping):
        return 1
    raw_pages = meta.get("totalPages")
    if raw_pages is None or isinstance(raw_pages, bool):
        return 1
    if isinstance(raw_pages, int):
        return max(0, raw_pages)
    if isinstance(raw_pages, str) and raw_pages.strip().isdigit():
        return int(raw_pages.strip())
    return 1


class _RatePacer:

    def __init__(
        self,
        min_interval_s: float,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._monotonic = monotonic
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed_at: float | None = None

    def wait(self) -> None:
        if self._min_interval_s <= 0.0:
            return
        with self._lock:
            now = self._monotonic()
            target = now if self._next_allowed_at is None else max(now, self._next_allowed_at)
            delay = target - now
            self._next_allowed_at = target + self._min_interval_s
        if delay > 0.0:
            self._sleep(delay)


class ErcotTokenProvider:

    def __init__(
        self,
        http: HttpClient,
        credentials: ErcotCredentials,
        *,
        token_url: str = DEFAULT_TOKEN_URL,
        client_id: str = DEFAULT_CLIENT_ID,
        scope: str = DEFAULT_SCOPE,
        timeout_s: float = 30.0,
        refresh_margin_s: float = DEFAULT_TOKEN_REFRESH_MARGIN_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._http = http
        self._creds = credentials
        self._token_url = token_url
        self._client_id = client_id
        self._scope = scope
        self._timeout_s = timeout_s
        self._refresh_margin_s = max(0.0, float(refresh_margin_s))
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at = 0.0

    def _is_valid(self, now: float) -> bool:
        return self._token is not None and (now + self._refresh_margin_s) < self._expires_at

    def get_token(self, *, force_refresh_if: str | None = None) -> str:
        now = self._monotonic()
        if force_refresh_if is None and self._is_valid(now):
            assert self._token is not None
            return self._token
        with self._lock:
            now = self._monotonic()
            should_keep = self._is_valid(now) and (
                force_refresh_if is None or self._token != force_refresh_if
            )
            if should_keep:
                assert self._token is not None
                return self._token
            token, expires_at = self._fetch_token()
            self._token, self._expires_at = token, expires_at
            return token

    def _post_token(self) -> bytes:
        body = {
            "grant_type": "password",
            "username": self._creds.username,
            "password": self._creds.password,
            "response_type": "id_token",
            "scope": self._scope,
            "client_id": self._client_id,
        }
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }
        return self._http.post(self._token_url, data=body, headers=headers, timeout_s=self._timeout_s)

    def _fetch_token(self) -> tuple[str, float]:
        for attempt in (0, 1):
            try:
                raw = self._post_token()
                break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 1:
                    raise
            except requests.HTTPError as exc:
                code = _http_status(exc)
                if code in (400, 401, 403):
                    raise ErcotAuthError(
                        f"ERCOT token request failed (HTTP {code}); "
                        "verify ERCOT_API_USERNAME and ERCOT_API_PASSWORD."
                    ) from None
                if code in _TRANSIENT_TOKEN_STATUSES and attempt == 0:
                    continue
                raise ErcotAuthError(f"ERCOT token request failed (HTTP {code}).") from None
        payload = _decode_json_object(raw, "ERCOT token endpoint")
        token = payload.get("id_token")
        if not isinstance(token, str) or not token.strip():
            raise ErcotAuthError("ERCOT token response missing id_token.")
        ttl = _parse_expires_in(payload.get("expires_in"))
        return token.strip(), self._monotonic() + ttl


class ErcotClient:

    def __init__(
        self,
        http: HttpClient,
        credentials: ErcotCredentials,
        *,
        base_url: str = DEFAULT_API_BASE_URL,
        token_url: str = DEFAULT_TOKEN_URL,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_pages: int = MAX_PAGES,
        timeout_s: float = 30.0,
        min_request_interval_s: float = DEFAULT_MIN_REQUEST_INTERVAL_S,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._creds = credentials
        self._base_url = base_url.rstrip("/")
        self._page_size = require_pos_int(page_size, "page_size")
        self._max_pages = require_pos_int(max_pages, "max_pages")
        self._timeout_s = timeout_s
        self._pacer = _RatePacer(min_request_interval_s, monotonic=monotonic, sleep=sleep)
        self._tokens = ErcotTokenProvider(
            http, credentials, token_url=token_url, timeout_s=timeout_s, monotonic=monotonic
        )

    def _page_url(self, local_from: str, local_to: str, page: int) -> str:
        query = urlencode({
            "AGCExecTimeFrom": local_from, "AGCExecTimeTo": local_to,
            "page": page, "size": self._page_size,
        })
        return f"{self._base_url}{ESR_ENDPOINT_PATH}?{query}"

    def _get_page(self, local_from: str, local_to: str, page: int) -> Mapping[str, object]:
        url = self._page_url(local_from, local_to, page)
        force_token: str | None = None
        for attempt in (0, 1):
            token = self._tokens.get_token(force_refresh_if=force_token)
            headers = {
                "Authorization": f"Bearer {token}",
                "Ocp-Apim-Subscription-Key": self._creds.subscription_key,
                "Accept": "application/json",
            }
            self._pacer.wait()
            try:
                return _decode_json_object(self._http.get(url, headers=headers, timeout_s=self._timeout_s), "ERCOT API")
            except requests.HTTPError as exc:
                code = _http_status(exc)
                if code == 401 and attempt == 0:
                    force_token = token
                    continue
                if code == 401:
                    raise ErcotAuthError("ERCOT API authentication failed (HTTP 401).") from None
                if code == 403:
                    raise ErcotAuthError(
                        "ERCOT API access forbidden (HTTP 403); "
                        "verify ERCOT_ESR_API_SUBSCRIPTION_KEY and US IP access."
                    ) from None
                raise
        raise ErcotAuthError("ERCOT API authentication failed (HTTP 401).")

    def fetch_window(
        self,
        local_from: str,
        local_to: str,
        *,
        quality: Quality,
        start_utc: int | None = None,
        end_utc: int | None = None,
        expected_timestamps: Iterable[int] = (),
        include_entities: frozenset[str] | None = None,
    ) -> ErcotBatch:
        acc = ErcotIntervalAccumulator()
        page = 1
        while True:
            payload = self._get_page(local_from, local_to, page)
            total_pages = _parse_total_pages(payload)
            if total_pages > self._max_pages:
                raise RuntimeError(
                    f"ERCOT response totalPages ({total_pages}) exceeds max_pages ({self._max_pages})"
                )
            data = payload.get("data")
            if not isinstance(data, list) or not data:
                break
            acc.add_page(payload, start_utc=start_utc, end_utc=end_utc)
            if page >= total_pages:
                break
            page += 1
        return acc.build(
            quality, expected_timestamps=expected_timestamps, include_entities=include_entities
        )
