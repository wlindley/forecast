"""Boundary tests for infra/forecast-data/setup.sh and systemd units."""

import configparser
import os
import shutil
import subprocess
import unittest

INFRA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMD_DIR = os.path.join(INFRA_DIR, "systemd")
SCRIPTS = sorted(f for f in os.listdir(INFRA_DIR) if f.endswith(".sh"))
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_setup(*args):
    return subprocess.run(
        ["bash", os.path.join(INFRA_DIR, "setup.sh"), *args],
        capture_output=True, text=True,
    )


def parse_unit(path):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(path, encoding="utf-8")
    return parser


class StaticChecksTest(unittest.TestCase):
    def test_scripts_parse(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                path = os.path.join(INFRA_DIR, script)
                self.assertEqual(subprocess.run(["bash", "-n", path]).returncode, 0)

    @unittest.skipUnless(shutil.which("shellcheck"), "shellcheck not installed")
    def test_scripts_pass_shellcheck(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                result = subprocess.run(
                    ["shellcheck", "-x", script], cwd=INFRA_DIR,
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout)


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
            "forecast-data-reconcile.timer": "*-*-* 02:30:00 UTC",
            "forecast-data-backup.timer": "*-*-* 03:30:00 UTC",
        }
        for name, schedule in expected.items():
            with self.subTest(timer=name):
                unit = parse_unit(os.path.join(SYSTEMD_DIR, name))
                self.assertEqual(unit["Timer"]["OnCalendar"], schedule)
                target_service = unit["Timer"]["Unit"]
                self.assertTrue(os.path.isfile(os.path.join(SYSTEMD_DIR, target_service)))

    def test_all_services_enforce_isolation_and_hardening(self):
        services = sorted(f for f in os.listdir(SYSTEMD_DIR) if f.endswith(".service"))
        self.assertGreaterEqual(len(services), 5)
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
        web = parse_unit(os.path.join(SYSTEMD_DIR, "forecast-data-web.service"))
        self.assertIn("--host 127.0.0.1", web["Service"]["ExecStart"])
        self.assertNotIn("0.0.0.0", web["Service"]["ExecStart"])


if __name__ == "__main__":
    unittest.main()
