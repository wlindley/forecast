"""Boundary tests for the agents-vm entry scripts.

The scripts change the host, so tests cover only what runs before any
change: static checks (bash -n, shellcheck) and argument/root validation.
"""

import os
import subprocess
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

VM_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(VM_DIR.glob("*.sh"))
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_script(name, *args):
    return subprocess.run(["bash", str(VM_DIR / name), *args],
                          capture_output=True, text=True)


class StaticChecksTest(unittest.TestCase):
    def test_scripts_parse_and_pass_shellcheck(self):
        assert_bash_syntax_and_shellcheck(self, SCRIPTS, script_dir=VM_DIR)


class AddAgentArgumentsTest(unittest.TestCase):
    def test_requires_a_name(self):
        result = run_script("add-agent.sh")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: add-agent.sh <agent-name>", result.stderr)

    def test_rejects_extra_arguments(self):
        self.assertEqual(run_script("add-agent.sh", "a", "b").returncode, 2)

    def test_rejects_invalid_name(self):
        result = run_script("add-agent.sh", "Bad Name")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid agent name", result.stderr)

    @NON_ROOT
    def test_requires_root(self):
        result = run_script("add-agent.sh", "forecast-agent")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class BootstrapArgumentsTest(unittest.TestCase):
    def test_rejects_arguments(self):
        result = run_script("bootstrap.sh", "extra")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: bootstrap.sh", result.stderr)

    @NON_ROOT
    def test_requires_root(self):
        result = run_script("bootstrap.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class OpsAgentConfigTest(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(VM_DIR, "ops-agent-config.yaml")) as f:
            self.config = f.read()

    def test_ships_agent_run_logs_of_every_agent_user(self):
        self.assertIn("    agent-runs:\n", self.config)
        self.assertIn("/home/*/logs/agent-runs/*.json", self.config)

    def test_ships_runner_diagnostics_of_every_agent_user(self):
        self.assertIn("    runner-diag:\n", self.config)
        self.assertIn("/home/*/actions-runner/_diag/*.log", self.config)

    def test_pipeline_uses_both_receivers(self):
        self.assertIn("receivers: [agent-runs, runner-diag]", self.config)


if __name__ == "__main__":
    unittest.main()
