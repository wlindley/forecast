"""GitHub App JWT signing, token exchange, and workflow_dispatch client.

User docs:
    cfg = DispatchConfig(app_id=6053044, installation_id=188885366,
                         repo="wlindley/forecast", workflow="issue-agent.yml",
                         ref="main", private_key_pem=pem)
    GitHubDispatcher(cfg).dispatch()

Maintainer docs:
    Design §14.4. `cryptography` is imported lazily in `rs256_sign` so unit
    tests need stdlib only and ignored/ping requests skip loading OpenSSL.
    `iat` is backdated 60 s for skew; `exp` is +9 min (GitHub caps at 10 min).
    Error messages never include JWTs, installation tokens, or private keys.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping

_JWT_SKEW_S, _JWT_LIFETIME_S, _HTTP_TIMEOUT_S = 60, 540, 20
_API_ROOT, _API_VERSION = "https://api.github.com", "2022-11-28"

Signer = Callable[[bytes, str], bytes]
HttpPost = Callable[[str, Mapping[str, str], bytes], tuple[int, str]]


class DispatchError(RuntimeError):
    """Raised when App token exchange or workflow_dispatch fails."""


@dataclass(frozen=True)
class DispatchConfig:
    app_id: int
    installation_id: int
    repo: str
    workflow: str
    ref: str
    private_key_pem: str

    def __post_init__(self) -> None:
        for name, val in (("app_id", self.app_id), ("installation_id", self.installation_id)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        parts = self.repo.split("/")
        if len(parts) != 2 or not all(p and p == p.strip() for p in parts):
            raise ValueError("repo must be in 'owner/name' format")
        if not self.workflow or "/" in self.workflow or any(c.isspace() for c in self.workflow):
            raise ValueError("workflow must be a single filename without whitespace")
        if not self.ref or any(c.isspace() for c in self.ref):
            raise ValueError("ref must be non-empty without whitespace")
        if not self.private_key_pem:
            raise ValueError("private_key_pem must be non-empty")


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def rs256_sign(data: bytes, pem: str) -> bytes:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    key = serialization.load_pem_private_key(pem.encode("utf-8"), password=None)
    return key.sign(data, padding.PKCS1v15(), hashes.SHA256())


def urllib_post(url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_S) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace") if exc.fp else ""
    except urllib.error.URLError as exc:
        raise DispatchError(f"GitHub API request failed: {exc.reason}") from exc


def build_jwt(app_id: int, private_key_pem: str, *, now: int | None = None,
              sign: Signer = rs256_sign) -> str:
    ts = int(time.time()) if now is None else now
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode())
    claims = {"iat": ts - _JWT_SKEW_S, "exp": ts + _JWT_LIFETIME_S, "iss": str(app_id)}
    payload = _b64url(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}"
    return f"{signing_input}.{_b64url(sign(signing_input.encode('ascii'), private_key_pem))}"


def _api_headers(bearer: str, *, json_body: bool = False) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {bearer}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": _API_VERSION, "User-Agent": "forecast-webhook-dispatch"}
    return headers | ({"Content-Type": "application/json"} if json_body else {})


class GitHubDispatcher:
    def __init__(self, config: DispatchConfig, *, sign: Signer = rs256_sign,
                 post: HttpPost = urllib_post, now: Callable[[], int] | None = None) -> None:
        self._config, self._sign, self._post, self._now = config, sign, post, now

    def dispatch(self) -> None:
        token = self._exchange_token()
        url = (f"{_API_ROOT}/repos/{self._config.repo}/actions/workflows/"
               f"{self._config.workflow}/dispatches")
        status, _ = self._post(url, _api_headers(token, json_body=True),
                               json.dumps({"ref": self._config.ref}).encode("utf-8"))
        if not 200 <= status < 300:
            raise DispatchError(f"GitHub workflow_dispatch failed (HTTP {status})")

    def _exchange_token(self) -> str:
        ts = int(time.time()) if self._now is None else self._now()
        jwt = build_jwt(self._config.app_id, self._config.private_key_pem, now=ts, sign=self._sign)
        url = f"{_API_ROOT}/app/installations/{self._config.installation_id}/access_tokens"
        status, raw = self._post(url, _api_headers(jwt), b"")
        if not 200 <= status < 300:
            raise DispatchError(f"GitHub token exchange failed (HTTP {status})")
        try:
            token = json.loads(raw).get("token")
        except (ValueError, AttributeError) as exc:
            raise DispatchError("GitHub token exchange returned malformed JSON") from exc
        if not isinstance(token, str) or not token:
            raise DispatchError("GitHub token exchange returned no token")
        return token
