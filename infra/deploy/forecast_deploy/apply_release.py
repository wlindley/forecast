"""Privileged release activator (`forecast-deploy-apply` core logic).

User docs:
    Construct `ReleaseActivator(paths, runner)` and call `activate(release_id)`
    to validate units in memory, atomically swap `/opt/forecast-data/current`,
    sync `/etc/systemd/system/forecast-data-*` and `/etc/forecast-data/config.env`,
    and reload/restart services. Call `status()` for read-only web diagnostics.

Maintainer docs:
    Depends on `models`, `boundaries`, and `unit_validator`. Runs as `root`
    under `#!/usr/bin/python3 -I` via `apply_cli.py`, so it NEVER executes any
    code from the release directory and validates all release paths and systemd
    units BEFORE mutating `/opt/forecast-data/current` or `/etc/systemd/system`.
"""

from __future__ import annotations

import os
from pathlib import Path

from forecast_deploy.boundaries import (
    CommandRunner,
    atomic_symlink_swap,
    atomic_write_text,
    read_current_release_id,
)
from forecast_deploy.models import (
    UNIT_NAME_RE,
    ApplySummary,
    DeployError,
    DeployPaths,
    ReleaseId,
    UnitFile,
)
from forecast_deploy.unit_validator import (
    WEB_SERVICE_NAME,
    render_config_env,
    validate_config_env,
    validate_release_units,
)


class ReleaseActivator:
    """Root-side atomic release activator and read-only service status reporter."""

    def __init__(
        self,
        paths: DeployPaths,
        runner: CommandRunner,
        *,
        systemd_dir: Path = Path("/etc/systemd/system"),
        config_env_path: Path = Path("/etc/forecast-data/config.env"),
    ) -> None:
        self._paths = paths
        self._runner = runner
        self._systemd_dir = systemd_dir
        self._config_env_path = config_env_path

    def activate(self, release_id_raw: str) -> ApplySummary:
        """Validate release + units, atomically switch `current`, sync systemd, and restart."""
        release_id = ReleaseId(release_id_raw)
        release_dir = self._validate_release_layout(release_id)
        units = validate_release_units(release_dir / "infra" / "forecast-data" / "systemd")
        previous = read_current_release_id(self._paths.current_link)

        atomic_symlink_swap(f"releases/{release_id.value}", self._paths.current_link)
        self._ensure_compat_symlinks()
        installed, removed = self._sync_systemd_units(units)
        config_updated = self._refresh_config_env()
        restarted_timers = self._reload_and_restart(units, set(installed))

        return ApplySummary(
            release_id=release_id.value,
            previous_release_id=previous,
            installed_units=installed,
            removed_units=removed,
            restarted_timers=restarted_timers,
            config_updated=config_updated,
        )

    def status(self) -> str:
        """Return bounded `systemctl status` and `journalctl` output for `forecast-data-web`."""
        st = self._runner.run(["systemctl", "status", WEB_SERVICE_NAME, "--no-pager", "--lines=20"])
        jr = self._runner.run(["journalctl", "-u", WEB_SERVICE_NAME, "-n", "40", "--no-pager"])
        return (
            f"--- systemctl status {WEB_SERVICE_NAME} (rc={st.returncode}) ---\n"
            f"{st.stdout}{st.stderr}\n"
            f"--- journalctl -u {WEB_SERVICE_NAME} (rc={jr.returncode}) ---\n"
            f"{jr.stdout}{jr.stderr}"
        )

    def _validate_release_layout(self, release_id: ReleaseId) -> Path:
        rel_dir = self._paths.release_dir(release_id)
        if not rel_dir.is_dir() or rel_dir.is_symlink():
            raise DeployError(f"Release directory missing or symlinked: {rel_dir}")
        if not (rel_dir / "forecast_data").is_dir():
            raise DeployError(f"Release missing forecast_data package: {rel_dir}")
        venv_link = rel_dir / "venv"
        if not venv_link.is_symlink():
            raise DeployError(f"Release venv must be a symlink: {venv_link}")
        resolved_venv = venv_link.resolve()
        venvs_root = self._paths.venvs_dir.resolve()
        if not resolved_venv.is_relative_to(venvs_root) or resolved_venv == venvs_root:
            raise DeployError(f"Release venv escapes venvs dir: {resolved_venv}")
        if not (resolved_venv / "bin" / "python").exists():
            raise DeployError(f"Release venv missing bin/python: {resolved_venv}")
        return rel_dir

    def _ensure_compat_symlinks(self) -> None:
        for link, target in (
            (self._paths.app_compat_link, "current"),
            (self._paths.venv_compat_link, "current/venv"),
        ):
            if link.is_symlink() and os.readlink(link) == target:
                continue
            if not link.exists() or link.is_symlink():
                atomic_symlink_swap(target, link)

    def _sync_systemd_units(self, units: tuple[UnitFile, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        installed: list[str] = []
        desired = {u.name for u in units}
        for unit in units:
            dest = self._systemd_dir / unit.name
            if not dest.is_file() or dest.read_text(encoding="utf-8") != unit.content:
                atomic_write_text(dest, unit.content, mode=0o644)
                installed.append(unit.name)
        removed: list[str] = []
        for existing in sorted(self._systemd_dir.iterdir(), key=lambda p: p.name):
            if not UNIT_NAME_RE.fullmatch(existing.name) or existing.name in desired:
                continue
            # Best-effort stop/disable before deleting an obsolete managed unit.
            self._runner.run(["systemctl", "disable", "--now", existing.name])
            existing.unlink(missing_ok=True)
            removed.append(existing.name)
        return tuple(installed), tuple(removed)

    def _refresh_config_env(self) -> bool:
        if not self._config_env_path.is_file():
            return False
        raw = self._config_env_path.read_text(encoding="utf-8")
        bucket_uri, data_dir = validate_config_env(raw)
        rendered = render_config_env(bucket_uri, data_dir)
        if rendered == raw:
            return False
        atomic_write_text(self._config_env_path, rendered, mode=0o640, preserve_owner=True)
        return True

    def _reload_and_restart(self, units: tuple[UnitFile, ...], changed: set[str]) -> tuple[str, ...]:
        self._must_run(["systemctl", "daemon-reload"])
        restarted: list[str] = []
        for unit in units:
            if not unit.is_timer:
                continue
            self._must_run(["systemctl", "enable", "--now", unit.name])
            if unit.name in changed:
                self._must_run(["systemctl", "restart", unit.name])
                restarted.append(unit.name)
        self._must_run(["systemctl", "enable", WEB_SERVICE_NAME])
        self._must_run(["systemctl", "restart", WEB_SERVICE_NAME])
        return tuple(restarted)

    def _must_run(self, cmd: list[str]) -> None:
        res = self._runner.run(cmd)
        if res.returncode != 0:
            raise DeployError(f"Command failed ({res.returncode}): {' '.join(cmd)}: {res.stderr.strip()}")
