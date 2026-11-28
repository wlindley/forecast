"""Boundary tests for infra/agents-vm/lib.sh (pure helpers, no root needed)."""

import os
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(HERE), "lib.sh")


def call(function, *args):
    """Source lib.sh in a fresh bash and call one function with args."""
    script = 'source "$0"; "$@"'
    return subprocess.run(["bash", "-c", script, LIB, function, *args],
                          capture_output=True, text=True)


class ValidAgentNameTest(unittest.TestCase):
    def assert_valid(self, name):
        self.assertEqual(call("valid_agent_name", name).returncode, 0, name)

    def assert_invalid(self, name):
        self.assertNotEqual(call("valid_agent_name", name).returncode, 0, name)

    def test_accepts_lowercase_with_hyphen(self):
        self.assert_valid("forecast-agent")

    def test_accepts_digits_after_first_letter(self):
        self.assert_valid("a1")

    def test_rejects_empty(self):
        self.assert_invalid("")

    def test_rejects_uppercase(self):
        self.assert_invalid("Forecast")

    def test_rejects_leading_digit(self):
        self.assert_invalid("1agent")

    def test_rejects_leading_hyphen(self):
        self.assert_invalid("-agent")

    def test_rejects_whitespace(self):
        self.assert_invalid("a b")

    def test_rejects_shell_metacharacters(self):
        self.assert_invalid("a;rm")

    def test_rejects_names_longer_than_32(self):
        self.assert_invalid("a" * 33)


class RequireRootTest(unittest.TestCase):
    @unittest.skipIf(os.geteuid() == 0, "needs a non-root user")
    def test_fails_with_message_for_non_root(self):
        result = call("require_root")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class AgentTmpfilesRuleTest(unittest.TestCase):
    def test_expires_run_logs_after_seven_days(self):
        result = call("agent_tmpfiles_rule", "/home/forecast-agent")
        self.assertEqual(result.stdout,
                         "e /home/forecast-agent/logs/agent-runs - - - 7d\n")


class RunnerUserUnitTest(unittest.TestCase):
    def setUp(self):
        self.unit = call("runner_user_unit", "/home/forecast-agent").stdout

    def test_runs_runner_from_agent_home(self):
        self.assertIn(
            "ExecStart=/home/forecast-agent/actions-runner/run.sh\n", self.unit)
        self.assertIn(
            "WorkingDirectory=/home/forecast-agent/actions-runner\n", self.unit)

    def test_restarts_and_starts_with_user_session(self):
        self.assertIn("Restart=always\n", self.unit)
        self.assertIn("WantedBy=default.target\n", self.unit)


if __name__ == "__main__":
    unittest.main()
