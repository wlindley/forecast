"""Boundary & security tests for forecast_deploy.unit_validator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from forecast_deploy.models import UnitValidationError
from forecast_deploy.unit_validator import (
    render_config_env,
    validate_config_env,
    validate_release_units,
)

VALID_WEB = """[Unit]
Description=Local forecast-data web explorer
After=network-online.target
Wants=network-online.target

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

VALID_POLL = """[Unit]
Description=Poll NZ EMI
After=network-online.target
ConditionFileNotEmpty=/etc/forecast-data/env

[Service]
Type=oneshot
User=forecast-data
Group=forecast-data
WorkingDirectory=/opt/forecast-data/app
EnvironmentFile=/etc/forecast-data/config.env
EnvironmentFile=-/etc/forecast-data/env
Environment=FORECAST_LOG_LEVEL=info
ExecStart=/opt/forecast-data/venv/bin/python -m forecast_data.cli poll --source nz_emi
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/forecast-data
UMask=0027
"""

VALID_TIMER = """[Unit]
Description=Run NZ EMI poller

[Timer]
OnCalendar=*:0/5
RandomizedDelaySec=15s
Persistent=false
Unit=forecast-data-poll-nz.service

[Install]
WantedBy=timers.target
"""


def _write_units(root: Path, mapping: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, content in mapping.items():
        (root / name).write_text(content, encoding="utf-8")
    return root


class UnitValidatorTest(unittest.TestCase):
    def test_accepts_valid_service_and_timer_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            units = validate_release_units(_write_units(Path(tmp), {
                "forecast-data-web.service": VALID_WEB,
                "forecast-data-poll-nz.service": VALID_POLL,
                "forecast-data-poll-nz.timer": VALID_TIMER,
            }))
        self.assertEqual([u.name for u in units], [
            "forecast-data-poll-nz.service",
            "forecast-data-poll-nz.timer",
            "forecast-data-web.service",
        ])

    def test_rejects_symlinks_bad_names_and_missing_web(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(UnitValidationError):
                validate_release_units(_write_units(base / "no-web", {
                    "forecast-data-poll-nz.service": VALID_POLL,
                }))
            d_bad = _write_units(base / "bad-name", {
                "forecast-data-web.service": VALID_WEB, "sshd.service": VALID_WEB,
            })
            with self.assertRaises(UnitValidationError):
                validate_release_units(d_bad)
            d_sym = _write_units(base / "sym", {"forecast-data-web.service": VALID_WEB})
            (d_sym / "forecast-data-poll-nz.service").symlink_to("/etc/passwd")
            with self.assertRaises(UnitValidationError):
                validate_release_units(d_sym)

    def test_rejects_hardening_and_directive_violations(self) -> None:
        cases = [
            ("wrong_user", VALID_WEB.replace("User=forecast-data", "User=root")),
            ("wrong_group", VALID_WEB.replace("Group=forecast-data", "Group=root")),
            ("missing_nnp", VALID_WEB.replace("NoNewPrivileges=true\n", "")),
            ("weak_protect_sys", VALID_WEB.replace("ProtectSystem=strict", "ProtectSystem=full")),
            ("missing_protect_home", VALID_WEB.replace("ProtectHome=true\n", "")),
            ("missing_private_tmp", VALID_WEB.replace("PrivateTmp=true\n", "")),
            ("extra_rw", VALID_WEB + "ReadWritePaths=/etc\n"),
            ("exec_start_pre", VALID_WEB.replace("[Install]", "ExecStartPre=/bin/sh -c id\n\n[Install]")),
            ("dynamic_user", VALID_WEB.replace("[Install]", "DynamicUser=true\n\n[Install]")),
            ("ambient_caps", VALID_WEB.replace("[Install]", "AmbientCapabilities=CAP_NET_BIND_SERVICE\n\n[Install]")),
            ("non_venv_exec", VALID_WEB.replace("/opt/forecast-data/current/venv/bin/python", "/usr/bin/python3")),
            ("dash_c_exec", VALID_WEB.replace("-m forecast_data.cli serve --host 127.0.0.1", "-c 'import os'")),
            ("bind_all_host", VALID_WEB.replace("--host 127.0.0.1", "--host 0.0.0.0")),
            ("bind_all_eq", VALID_WEB.replace("--host 127.0.0.1", "--host=0.0.0.0")),
            ("ld_preload", VALID_WEB.replace("Restart=on-failure", "Environment=LD_PRELOAD=/tmp/x.so")),
            ("env_path", VALID_WEB.replace("Restart=on-failure", "Environment=PATH=/tmp")),
            ("bad_env_file", VALID_WEB.replace("/etc/forecast-data/config.env", "/tmp/evil.env")),
            ("line_cont", VALID_WEB.replace("Restart=on-failure", "Restart=on-failure \\")),
        ]
        for label, bad_web in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(UnitValidationError):
                    validate_release_units(_write_units(Path(tmp), {"forecast-data-web.service": bad_web}))

    def test_accepts_forecasting_module_and_rejects_disallowed_modules(self) -> None:
        forecast_svc = VALID_POLL.replace(
            "ConditionFileNotEmpty=/etc/forecast-data/env\n", ""
        ).replace(
            "-m forecast_data.cli poll --source nz_emi",
            "-m forecasting.cli run --bootstrap-days 30 --lookback-minutes 60",
        )
        forecast_timer = VALID_TIMER.replace(
            "Unit=forecast-data-poll-nz.service",
            "Unit=forecast-data-forecast.service",
        )
        with tempfile.TemporaryDirectory() as tmp:
            units = validate_release_units(_write_units(Path(tmp), {
                "forecast-data-web.service": VALID_WEB,
                "forecast-data-forecast.service": forecast_svc,
                "forecast-data-forecast.timer": forecast_timer,
            }))
        self.assertIn("forecast-data-forecast.service", {u.name for u in units})

        for bad_mod in ("os", "forecasting_evil.cli", "evil.forecasting"):
            with self.subTest(module=bad_mod), tempfile.TemporaryDirectory() as tmp:
                bad_svc = forecast_svc.replace("-m forecasting.cli", f"-m {bad_mod}")
                with self.assertRaises(UnitValidationError):
                    validate_release_units(_write_units(Path(tmp), {
                        "forecast-data-web.service": VALID_WEB,
                        "forecast-data-forecast.service": bad_svc,
                    }))

    def test_rejects_timer_targeting_missing_service_or_bad_wantedby(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = _write_units(Path(tmp), {
                "forecast-data-web.service": VALID_WEB,
                "forecast-data-poll-nz.timer": VALID_TIMER,
            })
            with self.assertRaises(UnitValidationError):
                validate_release_units(d)
        with tempfile.TemporaryDirectory() as tmp:
            d = _write_units(Path(tmp), {
                "forecast-data-web.service": VALID_WEB,
                "forecast-data-poll-nz.service": VALID_POLL,
                "forecast-data-poll-nz.timer": VALID_TIMER.replace("timers.target", "multi-user.target"),
            })
            with self.assertRaises(UnitValidationError):
                validate_release_units(d)


class ConfigEnvValidationTest(unittest.TestCase):
    def test_validate_and_render_config_env_preserves_bucket_and_snap_path(self) -> None:
        raw = "FORECAST_DATA_DIR=/var/lib/forecast-data\nFORECAST_BACKUP_BUCKET=gs://my-proj-data/\n"
        bucket, data_dir = validate_config_env(raw)
        self.assertEqual((bucket, data_dir), ("gs://my-proj-data", "/var/lib/forecast-data"))
        rendered = render_config_env(bucket, data_dir)
        self.assertIn("PYTHONPATH=/opt/forecast-data/current\n", rendered)
        env = dict(line.split("=", 1) for line in rendered.splitlines())
        entries = env["PATH"].split(":")
        self.assertEqual(entries[0], "/opt/forecast-data/current/venv/bin")
        self.assertLess(entries.index("/usr/bin"), entries.index("/snap/google-cloud-cli/current/bin"))
        self.assertLess(entries.index("/snap/google-cloud-cli/current/bin"), entries.index("/snap/bin"))

    def test_rejects_invalid_config_env_bucket_or_data_dir(self) -> None:
        for bad in (
            "FORECAST_DATA_DIR=/var/lib/forecast-data\n",
            "FORECAST_BACKUP_BUCKET=s3://bad\n",
            "FORECAST_BACKUP_BUCKET=gs://valid-bucket/../x\n",
            "FORECAST_BACKUP_BUCKET=gs://valid-bucket\nFORECAST_DATA_DIR=relative\n",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(UnitValidationError):
                    validate_config_env(bad)


if __name__ == "__main__":
    unittest.main()
