"""Immutable domain models for atomic `forecast-data` deployments.

User docs:
    Import domain types (`ReleaseId`, `DeployPaths`, `HealthConfig`,
    `UnitFile`, `ReleaseMetadata`, `ApplySummary`, `DeployOutcome`) to pass
    validated release identifiers and layout paths across deploy stages.

Maintainer docs:
    Leaf module of `forecast_deploy` (Python 3.12 stdlib only, zero internal
    imports). Every constructor enforces security and domain invariants so
    invalid release IDs, path traversals, non-localhost health URLs, and
    non-positive timeouts are impossible to represent.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RELEASE_ID_RE = re.compile(r"^(?:bootstrap|(\d{8}T\d{6}Z)-[0-9a-f]{12})$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{12,40}$")
REQ_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
UNIT_NAME_RE = re.compile(r"^forecast-data-[a-z0-9-]+\.(service|timer)$")
LOCAL_HEALTH_URL_RE = re.compile(r"^http://(?:127\.0\.0\.1|localhost|\[::1\]):\d+/")


class DeployError(RuntimeError):
    """Operational failure during deployment, activation, or rollback."""


class UnitValidationError(ValueError):
    """Security or schema violation in a systemd unit or `config.env` file."""


@dataclass(frozen=True)
class ReleaseId:
    """Validated immutable release ID (`YYYYMMDDTHHMMSSZ-<sha12>` or `bootstrap`)."""

    value: str

    def __post_init__(self) -> None:
        match = RELEASE_ID_RE.fullmatch(self.value)
        if match is None:
            raise ValueError(f"Invalid release ID: {self.value!r}")
        if match.group(1) is not None:
            datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ")

    @classmethod
    def generate(cls, now_utc: datetime, sha: str) -> ReleaseId:
        if not SHA_RE.fullmatch(sha):
            raise ValueError(f"Invalid git SHA: {sha!r}")
        utc = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
        return cls(f"{utc:%Y%m%dT%H%M%SZ}-{sha[:12].lower()}")

    @staticmethod
    def sort_key(release_id: str) -> tuple[int, str]:
        # Why: ASCII 'b' > '2', so naive descending sort would put 'bootstrap' first.
        return (0 if release_id == "bootstrap" else 1, release_id)

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class DeployPaths:
    """Canonical `/opt/forecast-data` layout paths derived from a single root."""

    root: Path = Path("/opt/forecast-data")

    def __post_init__(self) -> None:
        if not self.root.is_absolute():
            raise ValueError(f"Deploy root must be absolute: {self.root!r}")

    @property
    def releases_dir(self) -> Path: return self.root / "releases"
    @property
    def venvs_dir(self) -> Path: return self.root / "venvs"
    @property
    def current_link(self) -> Path: return self.root / "current"
    @property
    def app_compat_link(self) -> Path: return self.root / "app"
    @property
    def venv_compat_link(self) -> Path: return self.root / "venv"
    @property
    def lock_file(self) -> Path: return self.root / ".deploy.lock"

    def release_dir(self, release_id: ReleaseId) -> Path:
        return self.releases_dir / release_id.value

    def venv_dir(self, req_hash: str) -> Path:
        if not REQ_HASH_RE.fullmatch(req_hash):
            raise ValueError(f"Invalid requirements hash: {req_hash!r}")
        return self.venvs_dir / req_hash


@dataclass(frozen=True)
class UnitFile:
    """Validated in-memory systemd unit content (eliminates TOCTOU re-reads)."""

    name: str
    content: str

    def __post_init__(self) -> None:
        if not UNIT_NAME_RE.fullmatch(self.name):
            raise UnitValidationError(f"Disallowed systemd unit name: {self.name!r}")
        if not self.content.strip():
            raise UnitValidationError(f"Unit file is empty: {self.name!r}")

    @property
    def is_service(self) -> bool: return self.name.endswith(".service")
    @property
    def is_timer(self) -> bool: return self.name.endswith(".timer")


@dataclass(frozen=True)
class ReleaseMetadata:
    """Metadata persisted to `<release>/release.json` for audit and rollback."""

    release_id: str
    sha: str
    deployed_at_utc: str
    req_hash: str
    units: tuple[str, ...]

    def __post_init__(self) -> None:
        ReleaseId(self.release_id)
        if self.sha != "bootstrap" and not SHA_RE.fullmatch(self.sha):
            raise ValueError(f"Invalid release SHA: {self.sha!r}")
        if not REQ_HASH_RE.fullmatch(self.req_hash):
            raise ValueError(f"Invalid req_hash: {self.req_hash!r}")
        if not self.deployed_at_utc.strip():
            raise ValueError("deployed_at_utc must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id, "sha": self.sha,
            "deployed_at_utc": self.deployed_at_utc, "req_hash": self.req_hash,
            "units": list(self.units),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReleaseMetadata:
        return cls(
            release_id=str(data["release_id"]), sha=str(data["sha"]),
            deployed_at_utc=str(data["deployed_at_utc"]), req_hash=str(data["req_hash"]),
            units=tuple(str(u) for u in data["units"]),
        )


DEFAULT_HEALTH_URL = "http://127.0.0.1:8080/api/health?mode=liveness"
DEFAULT_HEALTH_TIMEOUT_SECONDS = 30.0
DEFAULT_HEALTH_INTERVAL_SECONDS = 1.0
DEFAULT_HEALTH_REQUEST_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class HealthConfig:
    """Localhost-only `/api/health` polling parameters."""

    # Why `?mode=liveness`: skips cold Parquet/SQLite freshness scans during deploy verification
    # while remaining backwards-compatible with older releases (which ignore query params on `/api/health`).
    url: str = DEFAULT_HEALTH_URL
    timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS
    interval_seconds: float = DEFAULT_HEALTH_INTERVAL_SECONDS
    request_timeout_seconds: float = DEFAULT_HEALTH_REQUEST_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not LOCAL_HEALTH_URL_RE.match(self.url):
            raise ValueError(f"Health URL must target localhost HTTP: {self.url!r}")
        for name in ("timeout_seconds", "interval_seconds", "request_timeout_seconds"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")


@dataclass(frozen=True)
class HealthOutcome:
    healthy: bool
    attempts: int
    status_code: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class ApplySummary:
    release_id: str
    previous_release_id: str | None
    installed_units: tuple[str, ...]
    removed_units: tuple[str, ...]
    restarted_timers: tuple[str, ...]
    config_updated: bool


@dataclass(frozen=True)
class DeployOutcome:
    ok: bool
    release_id: str
    previous_release_id: str | None
    rolled_back: bool = False
    rollback_healthy: bool | None = None
    detail: str = ""
    diagnostics: str = ""
