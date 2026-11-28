"""Boundary tests for the agents-vm entry scripts.

The scripts change the host, so tests cover only what runs before any
change: static checks (bash -n, shellcheck) and argument/root validation.
"""

import os
import shutil
import subprocess
import unittest

VM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = sorted(f for f in os.listdir(VM_DIR) if f.endswith(".sh"))
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_script(name, *args):
    return subprocess.run(["bash", os.path.join(VM_DIR, name), *args],
                          capture_output=True, text=True)


class StaticChecksTest(unittest.TestCase):
    def test_scripts_parse(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                path = os.path.join(VM_DIR, script)
                self.assertEqual(subprocess.run(["bash", "-n", path]).returncode, 0)

    @unittest.skipUnless(shutil.which("shellcheck"), "shellcheck not installed")
    def test_scripts_pass_shellcheck(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                result = subprocess.run(["shellcheck", "-x", script], cwd=VM_DIR,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout)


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


if __name__ == "__main__":
    unittest.main()
