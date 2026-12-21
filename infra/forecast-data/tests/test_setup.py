import configparser
import os
import subprocess
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

INFRA_DIR = Path(__file__).resolve().parents[1]
SYSTEMD_DIR = INFRA_DIR / "systemd"
SCRIPTS = sorted(INFRA_DIR.glob("*.sh"))
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_setup(*args):
    return subprocess.run(
        ["bash", str(INFRA_DIR / "setup.sh"), *args],
        capture_output=True, text=True,
    )


def parse_unit(path):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(path, encoding="utf-8")
    return parser


class StaticChecksTest(unittest.TestCase):
    def test_scripts_parse_and_pass_shellcheck(self):
        assert_bash_syntax_and_shellcheck(self, SCRIPTS, script_dir=INFRA_DIR)


class SetupArgumentsTest(unittest.TestCase):
    def test_requires_bucket_argument(self):
        result = run_setup()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: setup.sh", result.stderr)

    def test_rejects_extra_arguments(self):
        self.assertEqual(run_setup("gs://bucket-a", "extra").returncode, 2)

    def test_rejects_invalid_bucket_uri(self):
        result = run_setup("http://not-gcs")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid GCS bucket URI", result.stderr)

    @NON_ROOT
    def test_requires_root_for_valid_bucket(self):
        result = run_setup("gs://valid-forecast-bucket")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class SystemdUnitsTest(unittest.TestCase):
    def test_expected_timers_reference_existing_services(self):
        expected = {
            "forecast-data-poll-nz.timer": "*:0/5",
            "forecast-data-poll-heatpump.timer": "*:0/15",
            "forecast-data-poll-ercot.timer": "*:0/5",
            "forecast-data-forecast.timer": "*:0/5",
            "forecast-data-promote.timer": "Sun *-*-* 17:00:00 America/Los_Angeles",
            "forecast-data-reconcile.timer": "*-*-* 02:30:00 UTC",
            "forecast-data-backup.timer": "*-*-* 03:30:00 UTC",
        }
        for name, schedule in expected.items():
            with self.subTest(timer=name):
                unit = parse_unit(os.path.join(SYSTEMD_DIR, name))
                self.assertEqual(unit["Timer"]["OnCalendar"], schedule)
                target_service = unit["Timer"]["Unit"]
                self.assertTrue(os.path.isfile(os.path.join(SYSTEMD_DIR, target_service)))

    def test_setup_enables_every_systemd_timer(self):
        setup_raw = (INFRA_DIR / "setup.sh").read_text(encoding="utf-8")
        timers = sorted(f for f in os.listdir(SYSTEMD_DIR) if f.endswith(".timer"))
        self.assertGreaterEqual(len(timers), 7)
        for timer in timers:
            with self.subTest(timer=timer):
                self.assertIn(timer, setup_raw)

    def test_all_services_enforce_isolation_and_hardening(self):
        services = sorted(f for f in os.listdir(SYSTEMD_DIR) if f.endswith(".service"))
        self.assertGreaterEqual(len(services), 6)
        for name in services:
            with self.subTest(service=name):
                path = os.path.join(SYSTEMD_DIR, name)
                with open(path, encoding="utf-8") as fh:
                    raw = fh.read()
                unit = parse_unit(path)
                svc = unit["Service"]
                self.assertEqual(svc["User"], "forecast-data")
                self.assertEqual(svc["Group"], "forecast-data")
                self.assertEqual(svc["ProtectSystem"], "strict")
                self.assertEqual(svc["ProtectHome"], "true")
                self.assertEqual(svc["NoNewPrivileges"], "true")
                self.assertEqual(svc["ReadWritePaths"], "/var/lib/forecast-data")
                self.assertEqual(svc["WorkingDirectory"], "/opt/forecast-data/current")
                self.assertTrue(svc["ExecStart"].startswith("/opt/forecast-data/current/venv/bin/python -m "))
                self.assertIn("EnvironmentFile=/etc/forecast-data/config.env\n", raw)
                self.assertIn("EnvironmentFile=-/etc/forecast-data/env\n", raw)

    def test_nz_poller_skips_when_env_empty_and_web_binds_localhost(self):
        nz = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-poll-nz.service"))
        self.assertEqual(nz["Unit"]["ConditionFileNotEmpty"], "/etc/forecast-data/env")
        ercot = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-poll-ercot.service"))
        self.assertEqual(ercot["Unit"]["ConditionFileNotEmpty"], "/etc/forecast-data/env")
        self.assertIn("--skip-if-unconfigured", ercot["Service"]["ExecStart"])
        web = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-web.service"))
        self.assertIn("--host 127.0.0.1", web["Service"]["ExecStart"])
        self.assertNotIn("0.0.0.0", web["Service"]["ExecStart"])
        fc = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-forecast.service"))
        self.assertIn("-m forecasting.cli run", fc["Service"]["ExecStart"])
        self.assertEqual(fc["Service"]["MemoryMax"], "1536M")
        rec = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-reconcile.service"))
        self.assertIn("--nz-days-back 14", rec["Service"]["ExecStart"])
        self.assertEqual(rec["Service"]["MemoryMax"], "1536M")

    def test_promote_service_and_timer_enforce_sunday_pacific_schedule_and_limits(self):
        svc = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-promote.service"))
        self.assertEqual(svc["Unit"]["After"], "network-online.target")
        self.assertEqual(svc["Unit"]["Wants"], "network-online.target")
        self.assertEqual(svc["Service"]["Type"], "oneshot")
        self.assertEqual(
            svc["Service"]["ExecStart"],
            "/opt/forecast-data/current/venv/bin/python -m forecasting.cli promote",
        )
        self.assertEqual(svc["Service"]["MemoryMax"], "1024M")
        tmr = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-promote.timer"))
        self.assertEqual(tmr["Timer"]["OnCalendar"], "Sun *-*-* 17:00:00 America/Los_Angeles")
        self.assertEqual(tmr["Timer"]["RandomizedDelaySec"], "60s")
        self.assertEqual(tmr["Timer"]["Persistent"], "false")
        self.assertEqual(tmr["Timer"]["Unit"], "forecast-data-promote.service")
        self.assertEqual(tmr["Install"]["WantedBy"], "timers.target")


if __name__ == "__main__":
    unittest.main()
