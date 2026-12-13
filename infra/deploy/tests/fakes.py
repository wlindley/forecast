"""Hand-written external-boundary fakes and fixtures for `forecast_deploy` tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecast_deploy.boundaries import Clock, CommandResult, CommandRunner, HttpClient, HttpResponse
from forecast_deploy.models import DeployPaths, ReleaseId

SAMPLE_WEB_UNIT = """[Unit]
Description=Local forecast-data web explorer
After=network-online.target

[Service]
Type=simple
User=forecast-data
Group=forecast-data
WorkingDirectory=/opt/forecast-data/current
EnvironmentFile=/etc/forecast-data/config.env
EnvironmentFile=-/etc/forecast-data/env
ExecStart=/opt/forecast-data/current/venv/bin/python -m forecast_data.cli serve --host 127.0.0.1 --port 8080
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/forecast-data
UMask=0027

[Install]
WantedBy=multi-user.target
"""

SAMPLE_POLL_UNIT = """[Unit]
Description=Poll HeatpumpMonitor
After=network-online.target

[Service]
Type=oneshot
User=forecast-data
Group=forecast-data
WorkingDirectory=/opt/forecast-data/current
EnvironmentFile=/etc/forecast-data/config.env
EnvironmentFile=-/etc/forecast-data/env
ExecStart=/opt/forecast-data/current/venv/bin/python -m forecast_data.cli poll --source heatpump
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/forecast-data
UMask=0027
"""

SAMPLE_TIMER_UNIT = """[Unit]
Description=Run HeatpumpMonitor poller

[Timer]
OnCalendar=*:0/15
Persistent=false
Unit=forecast-data-poll-heatpump.service

[Install]
WantedBy=timers.target
"""

DEFAULT_UNITS: dict[str, str] = {
    "forecast-data-web.service": SAMPLE_WEB_UNIT,
    "forecast-data-poll-heatpump.service": SAMPLE_POLL_UNIT,
    "forecast-data-poll-heatpump.timer": SAMPLE_TIMER_UNIT,
}


class FakeCommandRunner(CommandRunner):
    """In-memory `CommandRunner` recording commands and dispatching to a handler."""

    def __init__(
        self,
        handler: Callable[[tuple[str, ...], Mapping[str, str] | None], CommandResult] | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[str, ...]] = []
        self.envs: list[Mapping[str, str] | None] = []

    def run(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, timeout
        argv = tuple(cmd)
        self.calls.append(argv)
        self.envs.append(env)
        if self._handler is not None:
            return self._handler(argv, env)
        return CommandResult(0, "", "")


class FakeHttpClient(HttpClient):
    """Scripted `HttpClient` yielding queued `HttpResponse`s or raising `OSError`s."""

    def __init__(
        self,
        responses: Sequence[HttpResponse | Exception],
        *,
        on_get: Callable[[str, float], None] | None = None,
    ) -> None:
        self._queue: list[HttpResponse | Exception] = list(responses)
        self._on_get = on_get
        self.urls: list[str] = []
        self.timeouts: list[float] = []

    def get(self, url: str, *, timeout: float) -> HttpResponse:
        self.urls.append(url)
        self.timeouts.append(timeout)
        if self._on_get is not None:
            self._on_get(url, timeout)
        item = self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeClock(Clock):
    """Deterministic `Clock` advancing monotonic time on `sleep`."""

    def __init__(self, now: datetime | None = None) -> None:
        self._now = now or datetime(2026, 12, 8, 4, 0, 0, tzinfo=timezone.utc)
        self._mono = 0.0
        self.sleeps: list[float] = []

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self._mono += seconds
        self._now += timedelta(seconds=seconds)


def create_staged_release(
    paths: DeployPaths,
    release_id: str,
    *,
    units: Mapping[str, str] = DEFAULT_UNITS,
    requirements: str = "duckdb==1.0.0\n",
) -> Path:
    """Populate a valid immutable release directory and ready venv under `paths`."""
    req_hash = hashlib.sha256(requirements.encode("utf-8")).hexdigest()[:16]
    venv_dir = paths.venv_dir(req_hash)
    (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
    (venv_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".ready").write_text("ok\n", encoding="utf-8")
    rel_dir = paths.release_dir(ReleaseId(release_id))
    (rel_dir / "forecast_data").mkdir(parents=True, exist_ok=True)
    (rel_dir / "forecast_data" / "__init__.py").write_text("", encoding="utf-8")
    (rel_dir / "requirements.txt").write_text(requirements, encoding="utf-8")
    sd = rel_dir / "infra" / "forecast-data" / "systemd"
    sd.mkdir(parents=True, exist_ok=True)
    for name, content in units.items():
        (sd / name).write_text(content, encoding="utf-8")
    (rel_dir / "venv").symlink_to(f"../../venvs/{req_hash}")
    (rel_dir / "release.json").write_text(json.dumps({"release_id": release_id}), encoding="utf-8")
    return rel_dir
