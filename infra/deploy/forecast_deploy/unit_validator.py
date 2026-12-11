"""Strict allowlist validator for `forecast-data` systemd units and `config.env`.

User docs:
    Call `validate_release_units(systemd_dir)` to read and verify every
    `forecast-data-*.{service,timer}` file once into immutable `UnitFile`
    objects. Call `validate_config_env(raw)` and `render_config_env(...)` to
    safely preserve backup bucket settings when refreshing `config.env`.

Maintainer docs:
    Depends only on `forecast_deploy.models` and stdlib. Uses a custom strict
    INI parser (instead of `configparser`) so duplicate keys (`EnvironmentFile`)
    are preserved, line continuations are blocked, and unknown sections or
    directives fail closed before any privileged write occurs.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from forecast_deploy.models import UNIT_NAME_RE, UnitFile, UnitValidationError

WEB_SERVICE_NAME = "forecast-data-web.service"
_ALLOWED_WORKDIRS = frozenset({"/opt/forecast-data/current", "/opt/forecast-data/app"})
_ALLOWED_PYTHONS = frozenset({"/opt/forecast-data/current/venv/bin/python", "/opt/forecast-data/venv/bin/python"})
_ALLOWED_ENV_FILES = frozenset({"/etc/forecast-data/config.env", "-/etc/forecast-data/env"})
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_FORECAST_ENV_RE = re.compile(r"^FORECAST_[A-Z0-9_]+=[A-Za-z0-9_./:@,+-]+$")
_MODULE_RE = re.compile(r"^(?:forecast_[a-z0-9_]+|forecasting)(?:\.[a-z0-9_]+)*$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_DATA_DIR_RE = re.compile(r"^/[A-Za-z0-9_./-]+$")
_DURATION_RE = re.compile(r"^\d+(?:s|min|h)?$")
_RESOURCE_RE = re.compile(r"^\d+[KMGT%]?$")
_REQUIRED_SERVICE_KV: dict[str, str] = {
    "User": "forecast-data", "Group": "forecast-data", "NoNewPrivileges": "true",
    "PrivateTmp": "true", "ProtectSystem": "strict", "ProtectHome": "true",
    "ReadWritePaths": "/var/lib/forecast-data", "UMask": "0027",
}
_SERVICE_KEYS: dict[str, frozenset[str]] = {
    "Unit": frozenset({"Description", "After", "Wants", "Requires", "ConditionFileNotEmpty"}),
    "Service": frozenset({
        "Type", "WorkingDirectory", "EnvironmentFile", "Environment", "ExecStart",
        "Restart", "RestartSec", "TimeoutStartSec", "TimeoutStopSec", "MemoryMax", "CPUQuota",
        *_REQUIRED_SERVICE_KV,
    }),
    "Install": frozenset({"WantedBy"}),
}
_TIMER_KEYS: dict[str, frozenset[str]] = {
    "Unit": frozenset({"Description"}),
    "Timer": frozenset({"OnCalendar", "RandomizedDelaySec", "Persistent", "Unit"}),
    "Install": frozenset({"WantedBy"}),
}
_SNAP_GCLOUD_PATH = (
    "/opt/forecast-data/current/venv/bin:/usr/local/sbin:/usr/local/bin:"
    "/usr/sbin:/usr/bin:/sbin:/bin:/snap/google-cloud-cli/current/bin:"
    "/snap/google-cloud-sdk/current/bin:/snap/bin"
)


def _parse_unit_ini(name: str, raw: str) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    current: dict[str, list[str]] | None = None
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if line.rstrip().endswith("\\"):
            raise UnitValidationError(f"{name}:{lineno}: line continuations are forbidden")
        if stripped.startswith("[") and stripped.endswith("]"):
            sec_name = stripped[1:-1]
            if not sec_name or sec_name in sections:
                raise UnitValidationError(f"{name}:{lineno}: invalid or duplicate section [{sec_name}]")
            current = {}
            sections[sec_name] = current
            continue
        if current is None or "=" not in stripped:
            raise UnitValidationError(f"{name}:{lineno}: malformed directive")
        key, value = (part.strip() for part in stripped.split("=", 1))
        if not key or not value:
            raise UnitValidationError(f"{name}:{lineno}: empty key or value")
        current.setdefault(key, []).append(value)
    return sections


def _check_allowed_schema(
    name: str, sections: dict[str, dict[str, list[str]]],
    allowed: dict[str, frozenset[str]], required: frozenset[str],
) -> None:
    unknown_secs = set(sections) - set(allowed)
    if unknown_secs:
        raise UnitValidationError(f"{name}: disallowed sections {sorted(unknown_secs)}")
    missing_secs = required - set(sections)
    if missing_secs:
        raise UnitValidationError(f"{name}: missing sections {sorted(missing_secs)}")
    for sec, entries in sections.items():
        if set(entries) - allowed[sec]:
            raise UnitValidationError(f"{name}: disallowed keys in [{sec}]: {sorted(set(entries) - allowed[sec])}")


def _require_single(name: str, section: dict[str, list[str]], key: str) -> str:
    vals = section.get(key)
    if not vals or len(vals) != 1:
        raise UnitValidationError(f"{name}: expected single {key}")
    return vals[0]


def _validate_exec_start(name: str, exec_start: str) -> None:
    try:
        tokens = shlex.split(exec_start)
    except ValueError as exc:
        raise UnitValidationError(f"{name}: invalid ExecStart quoting: {exc}") from exc
    if len(tokens) < 3 or tokens[0] not in _ALLOWED_PYTHONS or tokens[1] != "-m":
        raise UnitValidationError(f"{name}: ExecStart must invoke venv python -m <forecast_*|forecasting module>")
    if not _MODULE_RE.fullmatch(tokens[2]):
        raise UnitValidationError(f"{name}: disallowed ExecStart module {tokens[2]!r}")
    if "serve" in tokens[3:] or name == WEB_SERVICE_NAME:
        host = _extract_host_flag(tokens[3:])
        if host is not None and host not in _LOCAL_HOSTS:
            raise UnitValidationError(f"{name}: serve --host must bind localhost, got {host!r}")
        if name == WEB_SERVICE_NAME and host is None:
            raise UnitValidationError(f"{name}: web service must pass explicit localhost --host")


def _extract_host_flag(args: list[str]) -> str | None:
    for idx, tok in enumerate(args):
        if tok == "--host" and idx + 1 < len(args):
            return args[idx + 1]
        if tok.startswith("--host="):
            return tok.split("=", 1)[1]
    return None


def _validate_service(name: str, sections: dict[str, dict[str, list[str]]]) -> None:
    _check_allowed_schema(name, sections, _SERVICE_KEYS, frozenset({"Unit", "Service"}))
    svc = sections["Service"]
    for key, expected in _REQUIRED_SERVICE_KV.items():
        if _require_single(name, svc, key) != expected:
            raise UnitValidationError(f"{name}: {key} must be {expected!r}")
    if _require_single(name, svc, "Type") not in ("simple", "oneshot"):
        raise UnitValidationError(f"{name}: Type must be simple or oneshot")
    if _require_single(name, svc, "WorkingDirectory") not in _ALLOWED_WORKDIRS:
        raise UnitValidationError(f"{name}: disallowed WorkingDirectory")
    env_files = svc.get("EnvironmentFile", [])
    if "/etc/forecast-data/config.env" not in env_files or not set(env_files) <= _ALLOWED_ENV_FILES:
        raise UnitValidationError(f"{name}: disallowed EnvironmentFile {env_files!r}")
    for entry in svc.get("Environment", []):
        if not _FORECAST_ENV_RE.fullmatch(entry):
            raise UnitValidationError(f"{name}: disallowed Environment={entry!r}")
    _validate_exec_start(name, _require_single(name, svc, "ExecStart"))
    _validate_optional_service_fields(name, sections)


def _validate_optional_service_fields(name: str, sections: dict[str, dict[str, list[str]]]) -> None:
    svc = sections["Service"]
    if "Restart" in svc and _require_single(name, svc, "Restart") not in ("no", "on-failure", "always"):
        raise UnitValidationError(f"{name}: invalid Restart policy")
    for dur_key in ("RestartSec", "TimeoutStartSec", "TimeoutStopSec"):
        if dur_key in svc and not _DURATION_RE.fullmatch(_require_single(name, svc, dur_key)):
            raise UnitValidationError(f"{name}: invalid duration for {dur_key}")
    for res_key in ("MemoryMax", "CPUQuota"):
        if res_key in svc and not _RESOURCE_RE.fullmatch(_require_single(name, svc, res_key)):
            raise UnitValidationError(f"{name}: invalid limit for {res_key}")
    if "Install" in sections and sections["Install"].get("WantedBy") not in (None, ["multi-user.target"]):
        raise UnitValidationError(f"{name}: service WantedBy must be multi-user.target")
    cond = sections["Unit"].get("ConditionFileNotEmpty")
    if cond is not None and cond != ["/etc/forecast-data/env"]:
        raise UnitValidationError(f"{name}: disallowed ConditionFileNotEmpty {cond!r}")


def _validate_timer(name: str, sections: dict[str, dict[str, list[str]]], services: set[str]) -> None:
    _check_allowed_schema(name, sections, _TIMER_KEYS, frozenset({"Unit", "Timer", "Install"}))
    _require_single(name, sections["Unit"], "Description")
    _require_single(name, sections["Timer"], "OnCalendar")
    target = _require_single(name, sections["Timer"], "Unit")
    if target not in services:
        raise UnitValidationError(f"{name}: timer target {target!r} not in release services")
    if "Persistent" in sections["Timer"] and _require_single(name, sections["Timer"], "Persistent") not in ("true", "false"):
        raise UnitValidationError(f"{name}: Persistent must be true or false")
    if _require_single(name, sections["Install"], "WantedBy") != "timers.target":
        raise UnitValidationError(f"{name}: timer WantedBy must be timers.target")


def validate_release_units(systemd_dir: Path) -> tuple[UnitFile, ...]:
    """Read and validate all unit files in `systemd_dir` once into memory."""
    if not systemd_dir.is_dir() or systemd_dir.is_symlink():
        raise UnitValidationError(f"systemd directory missing or symlinked: {systemd_dir}")
    units: list[UnitFile] = []
    parsed: dict[str, dict[str, dict[str, list[str]]]] = {}
    for entry in sorted(systemd_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_file():
            raise UnitValidationError(f"Non-regular or symlinked unit entry: {entry.name}")
        if not UNIT_NAME_RE.fullmatch(entry.name):
            raise UnitValidationError(f"Disallowed filename in systemd dir: {entry.name}")
        raw = entry.read_text(encoding="utf-8")
        unit = UnitFile(entry.name, raw)
        parsed[unit.name] = _parse_unit_ini(unit.name, raw)
        units.append(unit)
    services = {u.name for u in units if u.is_service}
    if WEB_SERVICE_NAME not in services:
        raise UnitValidationError(f"Required unit missing: {WEB_SERVICE_NAME}")
    for unit in units:
        (_validate_service(unit.name, parsed[unit.name]) if unit.is_service
         else _validate_timer(unit.name, parsed[unit.name], services))
    return tuple(units)


def _normalize_bucket_uri(raw: str) -> str:
    if not raw.startswith("gs://") or any(ch.isspace() for ch in raw):
        raise UnitValidationError(f"Invalid GCS bucket URI: {raw!r}")
    rest = raw[5:].rstrip("/")
    if not rest:
        raise UnitValidationError(f"Empty GCS bucket URI: {raw!r}")
    parts = rest.split("/")
    if not _BUCKET_RE.fullmatch(parts[0]) or any(seg in ("", ".", "..") for seg in parts[1:]):
        raise UnitValidationError(f"Invalid GCS bucket or prefix: {raw!r}")
    return f"gs://{rest}"


def validate_config_env(raw: str) -> tuple[str, str]:
    """Extract and validate `(bucket_uri, data_dir)` from existing `config.env`."""
    values: dict[str, str] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise UnitValidationError(f"Malformed config.env line: {stripped!r}")
        key, val = stripped.split("=", 1)
        values[key.strip()] = val.strip()
    bucket_uri = _normalize_bucket_uri(values.get("FORECAST_BACKUP_BUCKET", ""))
    data_dir = values.get("FORECAST_DATA_DIR", "/var/lib/forecast-data")
    if not _DATA_DIR_RE.fullmatch(data_dir) or ".." in data_dir.split("/"):
        raise UnitValidationError(f"Invalid FORECAST_DATA_DIR: {data_dir!r}")
    return bucket_uri, data_dir


def render_config_env(bucket_uri: str, data_dir: str = "/var/lib/forecast-data") -> str:
    """Render canonical `/etc/forecast-data/config.env` targeting `/opt/forecast-data/current`."""
    norm_bucket = _normalize_bucket_uri(bucket_uri)
    if not _DATA_DIR_RE.fullmatch(data_dir) or ".." in data_dir.split("/"):
        raise UnitValidationError(f"Invalid data_dir: {data_dir!r}")
    return (
        f"FORECAST_DATA_DIR={data_dir}\n"
        f"FORECAST_BACKUP_BUCKET={norm_bucket}\n"
        f"HOME={data_dir}\n"
        f"CLOUDSDK_CONFIG={data_dir}/.gcloud\n"
        f"PYTHONPATH=/opt/forecast-data/current\n"
        f"PATH={_SNAP_GCLOUD_PATH}\n"
    )
