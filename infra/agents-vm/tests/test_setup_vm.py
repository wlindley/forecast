from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

INFRA_DIR = Path(__file__).resolve().parents[2]
SETUP_VM_SH = INFRA_DIR / "setup-vm.sh"
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SETUP_VM_SH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class SetupVmScriptTest(unittest.TestCase):
    def test_passes_bash_syntax_and_shellcheck(self) -> None:
        assert_bash_syntax_and_shellcheck(self, [SETUP_VM_SH])

    def test_rejects_missing_or_extra_arguments(self) -> None:
        self.assertEqual(_run().returncode, 2)
        self.assertEqual(_run("gs://bucket-a", "forecast-agent", "extra").returncode, 2)

    def test_rejects_invalid_bucket_uri_or_agent_name(self) -> None:
        self.assertEqual(_run("s3://not-gcs").returncode, 2)
        self.assertEqual(_run("gs://valid-bucket", "Bad_Name").returncode, 2)

    @NON_ROOT
    def test_refuses_to_run_without_root(self) -> None:
        res = _run("gs://valid-bucket")
        self.assertEqual(res.returncode, 1)
        self.assertIn("root", res.stderr.lower())

    def test_invokes_all_host_setup_scripts_in_order(self) -> None:
        text = SETUP_VM_SH.read_text(encoding="utf-8")
        expected = [
            'bash "${HERE}/agents-vm/bootstrap.sh"',
            'bash "${HERE}/agents-vm/add-agent.sh" "${agent}"',
            'bash "${HERE}/forecast-data/setup.sh" "${bucket}"',
            'bash "${HERE}/deploy/setup.sh"',
            'bash "${HERE}/forecast-backtest/setup.sh" "${bucket}"',
        ]
        positions = [text.index(line) for line in expected]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
