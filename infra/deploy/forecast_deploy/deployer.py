"""Unprivileged release staging, health verification, rollback, and pruning.

User docs:
    Construct `Deployer(paths, runner, http_client, clock)` and call:
    - `deploy(source_dir, sha)` to validate units, build/reuse a content-addressed
      venv, stage an immutable release, smoke-test imports, invoke privileged
      activation, poll `/api/health`, auto-rollback on failure, and prune.
    - `rollback(target_id=None)` to activate the previous or named release.
    - `list_releases()` to list staged releases newest-first.

Maintainer docs:
    Depends on `models`, `boundaries`, `unit_validator`, and `drift`. Runs as
    the unprivileged `forecast-deploy` user; only privileged step is invoking
    `apply_cmd` (`sudo /usr/local/libexec/forecast-deploy-apply`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

from forecast_deploy.boundaries import Clock, CommandRunner, HttpClient, acquire_deploy_lock, read_current_release_id
from forecast_deploy.drift import format_helper_drift_hint
from forecast_deploy.models import (
    DeployError, DeployOutcome, DeployPaths, HealthConfig, HealthOutcome, ReleaseId, ReleaseMetadata, UnitFile,
    UnitValidationError,
)
from forecast_deploy.unit_validator import validate_release_units

DEFAULT_APPLY_CMD: tuple[str, ...] = ("sudo", "/usr/local/libexec/forecast-deploy-apply")
_OPTIONAL_PACKAGES: tuple[str, ...] = ("forecast_common", "forecasting")
_COPY_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def _set_world_readable(root: Path) -> None:
    """Apply `a+rX,go-w` recursively (skipping symlinks) so `forecast-data` can read."""
    for dirpath, _dirnames, filenames in os.walk(root):
        dpath = Path(dirpath)
        if not dpath.is_symlink():
            os.chmod(dpath, 0o755)
        for fname in filenames:
            fpath = dpath / fname
            if fpath.is_symlink():
                continue
            mode = os.stat(fpath).st_mode
            os.chmod(fpath, 0o755 if (mode & stat.S_IXUSR) else 0o644)


class Deployer:
    """Orchestrates unprivileged staging, activation, health polling, and rollback."""

    def __init__(
        self,
        paths: DeployPaths,
        runner: CommandRunner,
        http_client: HttpClient,
        clock: Clock,
        *,
        apply_cmd: Sequence[str] = DEFAULT_APPLY_CMD,
        health_cfg: HealthConfig = HealthConfig(),
        keep_releases: int = 5,
        python_bin: str = sys.executable,
        installed_pkg_dir: Path | None = None,
    ) -> None:
        if keep_releases < 1:
            raise ValueError(f"keep_releases must be >= 1, got {keep_releases!r}")
        self._paths = paths
        self._runner = runner
        self._http = http_client
        self._clock = clock
        self._apply_cmd = tuple(apply_cmd)
        self._health_cfg = health_cfg
        self._keep_releases = keep_releases
        self._python_bin = python_bin
        self._installed_pkg_dir = installed_pkg_dir

    def list_releases(self) -> tuple[str, ...]:
        """List valid staged release IDs sorted newest-first (`bootstrap` last)."""
        if not self._paths.releases_dir.is_dir():
            return ()
        valid: list[str] = []
        for entry in self._paths.releases_dir.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            try:
                valid.append(ReleaseId(entry.name).value)
            except ValueError:
                continue
        return tuple(sorted(valid, key=ReleaseId.sort_key, reverse=True))

    def deploy(self, source_dir: Path, sha: str) -> DeployOutcome:
        """Stage, smoke-test, activate, verify `/api/health`, rollback on failure, or prune."""
        with acquire_deploy_lock(self._paths.lock_file):
            units = self._preflight_source(source_dir)
            release_id = ReleaseId.generate(self._clock.now_utc(), sha)
            req_hash = hashlib.sha256((source_dir / "requirements.txt").read_bytes()).hexdigest()[:16]
            self._ensure_venv(req_hash, source_dir / "requirements.txt")
            rel_dir = self._stage_release(source_dir, release_id, sha, req_hash, units)
            previous = read_current_release_id(self._paths.current_link)
            smoke_err = self._run_smoke_test(rel_dir)
            if smoke_err is not None:
                shutil.rmtree(rel_dir, ignore_errors=True)
                return DeployOutcome(False, release_id.value, previous, detail=f"Smoke test failed: {smoke_err}")
            return self._activate_and_verify(release_id.value, previous)

    def rollback(self, target_id: str | None = None) -> DeployOutcome:
        """Activate `target_id` (or the newest non-current release) and verify `/api/health`."""
        with acquire_deploy_lock(self._paths.lock_file):
            current = read_current_release_id(self._paths.current_link)
            chosen = self._resolve_rollback_target(target_id, current)
            act = self._runner.run([*self._apply_cmd, "activate", chosen.value])
            if act.returncode != 0:
                diag = self._capture_diagnostics()
                return DeployOutcome(False, chosen.value, current, rolled_back=True,
                                     rollback_healthy=False, detail=act.stderr.strip(), diagnostics=diag)
            health = self.check_health()
            diag = "" if health.healthy else self._capture_diagnostics()
            return DeployOutcome(health.healthy, chosen.value, current, rolled_back=True,
                                 rollback_healthy=health.healthy, detail=health.detail, diagnostics=diag)

    def check_health(self) -> HealthOutcome:
        """Poll `health_cfg.url` until HTTP 200 with `{"status": "ok"}` or deadline expires."""
        cfg = self._health_cfg
        deadline = self._clock.monotonic() + cfg.timeout_seconds
        attempts, last_status, last_detail = 0, None, "health check timed out"
        while True:
            remaining = deadline - self._clock.monotonic()
            if attempts > 0 and remaining <= 0:
                return HealthOutcome(False, attempts, last_status, last_detail)
            attempts += 1
            # Clamp per-request timeout to remaining deadline so slow rollbacks never pile up past timeout_seconds.
            req_timeout = min(cfg.request_timeout_seconds, remaining) if remaining > 0 else cfg.request_timeout_seconds
            ok, last_status, last_detail = self._probe_once(cfg.url, req_timeout)
            if ok:
                return HealthOutcome(True, attempts, last_status, "ok")
            remaining = deadline - self._clock.monotonic()
            if remaining <= 0:
                return HealthOutcome(False, attempts, last_status, last_detail)
            self._clock.sleep(min(cfg.interval_seconds, remaining))

    def _probe_once(self, url: str, timeout: float) -> tuple[bool, int | None, str]:
        try:
            resp = self._http.get(url, timeout=timeout)
        except OSError as exc:
            return False, None, f"{type(exc).__name__}: {exc}"
        if resp.status != 200:
            return False, resp.status, f"HTTP {resp.status}: {resp.body[:200]}"
        try:
            payload = json.loads(resp.body)
        except ValueError as exc:
            return False, resp.status, f"Invalid JSON: {exc}"
        if isinstance(payload, dict) and payload.get("status") == "ok":
            return True, resp.status, "ok"
        return False, resp.status, f"Unexpected health payload: {resp.body[:200]}"

    def _preflight_source(self, source_dir: Path) -> tuple[UnitFile, ...]:
        if not (source_dir / "forecast_data").is_dir() or not (source_dir / "requirements.txt").is_file():
            raise DeployError(f"Source missing forecast_data/ or requirements.txt: {source_dir}")
        try:
            return validate_release_units(source_dir / "infra" / "forecast-data" / "systemd")
        except UnitValidationError as exc:
            # Why: surface stale /usr/local/lib/forecast-deploy on validation failures without blocking rollbacks.
            hint = format_helper_drift_hint(source_dir, installed_dir=self._installed_pkg_dir)
            if hint is not None:
                raise UnitValidationError(f"{exc}\n{hint}") from exc
            raise

    def _ensure_venv(self, req_hash: str, req_file: Path) -> Path:
        venv_dir = self._paths.venv_dir(req_hash)
        ready = venv_dir / ".ready"
        if ready.is_file():
            return venv_dir
        if venv_dir.exists():
            shutil.rmtree(venv_dir)
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        for cmd in (
            [self._python_bin, "-m", "venv", str(venv_dir)],
            [str(venv_dir / "bin" / "pip"), "install", "--quiet", "-r", str(req_file)],
        ):
            res = self._runner.run(cmd)
            if res.returncode != 0:
                raise DeployError(f"Venv build failed ({res.returncode}): {res.stderr.strip()}")
        _set_world_readable(venv_dir)
        ready.write_text("ok\n", encoding="utf-8")
        os.chmod(ready, 0o644)
        return venv_dir

    def _stage_release(
        self, source_dir: Path, release_id: ReleaseId, sha: str, req_hash: str, units: tuple[UnitFile, ...],
    ) -> Path:
        rel_dir = self._paths.release_dir(release_id)
        if rel_dir.exists():
            raise DeployError(f"Release directory already exists: {rel_dir}")
        self._paths.releases_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_dir / "forecast_data", rel_dir / "forecast_data", ignore=_COPY_IGNORE)
        for pkg in _OPTIONAL_PACKAGES:
            if (source_dir / pkg).is_dir():
                shutil.copytree(source_dir / pkg, rel_dir / pkg, ignore=_COPY_IGNORE)
        shutil.copy2(source_dir / "requirements.txt", rel_dir / "requirements.txt")
        sd = rel_dir / "infra" / "forecast-data" / "systemd"
        sd.mkdir(parents=True, exist_ok=True)
        for unit in units:
            (sd / unit.name).write_text(unit.content, encoding="utf-8")
        (rel_dir / "venv").symlink_to(f"../../venvs/{req_hash}")
        meta = ReleaseMetadata(release_id.value, sha, self._clock.now_utc().isoformat(),
                               req_hash, tuple(u.name for u in units))
        (rel_dir / "release.json").write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")
        _set_world_readable(rel_dir)
        return rel_dir

    def _run_smoke_test(self, rel_dir: Path) -> str | None:
        env = {"PYTHONPATH": str(rel_dir), "PATH": os.environ.get("PATH", "")}
        modules = ["forecast_data.cli", "forecast_data.web.app"]
        if (rel_dir / "forecast_common").is_dir():
            modules.insert(0, "forecast_common")
        if (rel_dir / "forecasting").is_dir():
            modules.append("forecasting.cli")
        expr = f"import {', '.join(modules)}"
        res = self._runner.run([str(rel_dir / "venv" / "bin" / "python"), "-c", expr], env=env)
        return None if res.returncode == 0 else (res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}")

    def _activate_and_verify(self, release_id: str, previous: str | None) -> DeployOutcome:
        act = self._runner.run([*self._apply_cmd, "activate", release_id])
        if act.returncode == 0:
            health = self.check_health()
            if health.healthy:
                self._prune(keep_ids={rid for rid in (release_id, previous) if rid})
                return DeployOutcome(True, release_id, previous, detail="healthy")
            failure = f"Health check failed after {health.attempts} attempt(s): {health.detail}"
        else:
            failure = f"Activation failed ({act.returncode}): {act.stderr.strip()}"
        diag = self._capture_diagnostics()
        if previous and previous != release_id:
            rb = self._runner.run([*self._apply_cmd, "activate", previous])
            rb_ok = rb.returncode == 0 and self.check_health().healthy
            return DeployOutcome(False, release_id, previous, rolled_back=True,
                                 rollback_healthy=rb_ok, detail=failure, diagnostics=diag)
        return DeployOutcome(False, release_id, previous, rolled_back=False, detail=failure, diagnostics=diag)

    def _resolve_rollback_target(self, target_id: str | None, current: str | None) -> ReleaseId:
        if target_id is not None:
            rid = ReleaseId(target_id)
            if not self._paths.release_dir(rid).is_dir():
                raise DeployError(f"Rollback target not found: {rid}")
            return rid
        candidates = [r for r in self.list_releases() if r != current]
        if not candidates:
            raise DeployError("No previous release available for rollback")
        return ReleaseId(candidates[0])

    def _capture_diagnostics(self) -> str:
        res = self._runner.run([*self._apply_cmd, "status"])
        return (res.stdout + res.stderr).strip()

    def _prune(self, *, keep_ids: set[str]) -> None:
        ordered = list(self.list_releases())
        retained = set(ordered[: self._keep_releases]) | keep_ids
        for rid in ordered:
            if rid not in retained:
                shutil.rmtree(self._paths.releases_dir / rid, ignore_errors=True)
        referenced_venvs: set[str] = set()
        for rid in self.list_releases():
            venv_link = self._paths.releases_dir / rid / "venv"
            if venv_link.is_symlink():
                referenced_venvs.add(Path(os.readlink(venv_link)).name)
        if self._paths.venvs_dir.is_dir():
            for venv in self._paths.venvs_dir.iterdir():
                if venv.name not in referenced_venvs:
                    shutil.rmtree(venv, ignore_errors=True)
