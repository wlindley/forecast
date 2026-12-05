"""Mint a 1-hour GitHub App installation token using stdlib + openssl.

User docs:
    cfg = AppConfig.parse(Path("tools/issue_agent/app.json").read_text())
    token = installation_token(cfg)   # suitable for GH_TOKEN
    cache = TokenCache(cfg)           # thread-safe, auto-refreshes every 30 min
    token = cache.token()

Maintainer docs:
    Design §13: events from an App token trigger `pull_request` workflows
    (including the required `unit-tests` check), unlike `GITHUB_TOKEN`.
    Python's stdlib has no RSA signer, so `openssl dgst -sha256 -sign` is
    used behind the injectable `Signer` boundary, and `urllib.request` sits
    behind `HttpPost`. `iat` is backdated 60 s for clock skew; `exp` is 9 min
    ahead (GitHub's hard cap is 10 min). `TokenCache` guards refresh with a
    lock so concurrent workers share one fresh token without racing.
"""
from __future__ import annotations

import base64
import json
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

DEFAULT_KEY_PATH = Path.home() / ".config" / "forecast-agent" / "app.pem"
DEFAULT_TOKEN_TTL_S = 1800.0
_JWT_SKEW_S = 60
_JWT_LIFETIME_S = 540
_API_VERSION = "2022-11-28"

Signer = Callable[[bytes, Path], bytes]
HttpPost = Callable[[str, Mapping[str, str]], str]
TokenMinter = Callable[["AppConfig"], str]


@dataclass(frozen=True)
class AppConfig:
    app_id: int
    installation_id: int
    key_path: Path = DEFAULT_KEY_PATH

    @classmethod
    def parse(cls, text: str, key_path: Path = DEFAULT_KEY_PATH) -> AppConfig:
        raw = json.loads(text)
        return cls(_positive_int(raw, "app_id"), _positive_int(raw, "installation_id"), key_path)


def _positive_int(raw: dict, field: str) -> int:
    val = raw.get(field)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"app config: {field!r} must be a positive integer")
    return val


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def openssl_sign(data: bytes, key_path: Path) -> bytes:
    if not key_path.is_file():
        raise FileNotFoundError(f"GitHub App private key not found: {key_path}")
    done = subprocess.run(["openssl", "dgst", "-sha256", "-sign", str(key_path)],
                          input=data, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"openssl sign failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def urllib_post(url: str, headers: Mapping[str, str]) -> str:
    req = urllib.request.Request(url, data=b"", headers=dict(headers), method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def build_jwt(app_id: int, key_path: Path, *, now: int | None = None,
              sign: Signer = openssl_sign) -> str:
    ts = int(time.time()) if now is None else now
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(json.dumps({
        "iat": ts - _JWT_SKEW_S, "exp": ts + _JWT_LIFETIME_S, "iss": str(app_id),
    }, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}"
    sig = _b64url(sign(signing_input.encode("ascii"), key_path))
    return f"{signing_input}.{sig}"


def installation_token(config: AppConfig, *, now: int | None = None,
                       sign: Signer = openssl_sign, post: HttpPost = urllib_post) -> str:
    jwt = build_jwt(config.app_id, config.key_path, now=now, sign=sign)
    url = f"https://api.github.com/app/installations/{config.installation_id}/access_tokens"
    headers = {"Authorization": f"Bearer {jwt}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": _API_VERSION}
    body = json.loads(post(url, headers))
    token = body.get("token")
    if not isinstance(token, str) or not token:
        raise RuntimeError(f"GitHub App token exchange returned no token: {body}")
    return token


class TokenCache:
    """Thread-safe cache refreshing a 1-hour installation token before expiry."""

    def __init__(
        self,
        config: AppConfig,
        *,
        ttl_s: float = DEFAULT_TOKEN_TTL_S,
        mint: TokenMinter = installation_token,
        mono: Callable[[], float] = time.monotonic,
    ):
        if isinstance(ttl_s, bool) or ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        self._config = config
        self._ttl_s = float(ttl_s)
        self._mint = mint
        self._mono = mono
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at = 0.0

    def token(self) -> str:
        with self._lock:
            now = self._mono()
            if self._token is None or now >= self._expires_at:
                self._token = self._mint(self._config)
                # Anchor expiry to pre-mint time so slow network calls never extend TTL.
                self._expires_at = now + self._ttl_s
            return self._token
