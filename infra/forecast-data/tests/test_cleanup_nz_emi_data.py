import os
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "cleanup-nz-emi-data.sh"
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_cleanup(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
    )


class CleanupNzEmiDataScriptTest(unittest.TestCase):
    def test_rejects_invalid_arguments(self):
        self.assertEqual(run_cleanup("--unknown").returncode, 2)
        self.assertEqual(run_cleanup("--start", "not-a-date").returncode, 2)
        self.assertEqual(run_cleanup("--workers", "0").returncode, 2)

    @NON_ROOT
    def test_requires_root_without_dry_run(self):
        result = run_cleanup()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)

    def test_dry_run_prints_full_cleanup_sequence_and_honors_flags(self):
        result = run_cleanup("--dry-run", "--start", "2026-01-01", "--workers", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        out = result.stdout
        self.assertIn("forecast_data.cli backup", out)
        self.assertIn("systemctl stop forecast-data-poll-nz.timer", out)
        self.assertIn("parquet/observations/source=nz_emi", out)
        self.assertIn("import sqlite3", out)
        self.assertIn("DELETE FROM live_observations WHERE source = 'nz_emi'", out)
        self.assertNotIn("sudo -u forecast-data sqlite3 ", out)
        self.assertIn("forecast_data.cli backfill --source nz_emi --start 2026-01-01 --workers 2", out)
        self.assertIn("forecast_data.cli poll --source nz_emi --lookback-minutes 1440", out)
        self.assertIn("forecast_data.cli verify", out)
        self.assertIn("systemctl start forecast-data-poll-nz.timer", out)

        skipped = run_cleanup("--dry-run", "--skip-pre-backup", "--skip-post-backup")
        self.assertEqual(skipped.returncode, 0, skipped.stderr)
        self.assertNotIn("forecast_data.cli backup", skipped.stdout)
