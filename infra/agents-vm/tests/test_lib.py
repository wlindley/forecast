import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(HERE), "lib.sh")


def call(function, *args):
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


class SwapConfigHelpersTest(unittest.TestCase):
    def test_renders_default_and_custom_swap_fstab_entry(self):
        self.assertEqual(call("swap_fstab_entry").stdout, "/swapfile none swap sw 0 0\n")
        self.assertEqual(call("swap_fstab_entry", "/var/swap").stdout, "/var/swap none swap sw 0 0\n")

    def test_renders_swappiness_sysctl_config(self):
        self.assertEqual(call("swap_sysctl_config").stdout, "vm.swappiness=10\n")

    def test_ensure_fstab_entry_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            fstab = Path(tmp) / "fstab"
            fstab.write_text("UUID=root / ext4 defaults 0 1\n", encoding="utf-8")
            entry = "/swapfile none swap sw 0 0"
            self.assertEqual(call("ensure_fstab_entry", str(fstab), entry).returncode, 0)
            self.assertEqual(call("ensure_fstab_entry", str(fstab), entry).returncode, 0)
            lines = fstab.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["UUID=root / ext4 defaults 0 1", entry])


class RunnerRestartDropinTest(unittest.TestCase):
    def test_renders_restart_dropin_with_rate_limit(self):
        dropin = call("runner_restart_dropin").stdout
        self.assertIn("Restart=always\n", dropin)
        self.assertIn("RestartSec=10\n", dropin)
        self.assertIn("StartLimitIntervalSec=300\n", dropin)
        self.assertIn("StartLimitBurst=10\n", dropin)

    def test_resolves_runner_unit_from_dot_service_and_rejects_invalid_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner_dir = root / "actions-runner"
            systemd_dir = root / "systemd"
            runner_dir.mkdir()
            systemd_dir.mkdir()
            unit_name = "actions.runner.wlindley-forecast.agents-vm.service"
            (systemd_dir / unit_name).write_text("[Service]\n", encoding="utf-8")
            (runner_dir / ".service").write_text(f"{unit_name}\n", encoding="utf-8")
            res = call("resolve_runner_service_unit", str(runner_dir), str(systemd_dir))
            self.assertEqual(res.returncode, 0)
            self.assertEqual(res.stdout.strip(), unit_name)

            (runner_dir / ".service").write_text("../evil.service\n", encoding="utf-8")
            bad = call("resolve_runner_service_unit", str(runner_dir), str(systemd_dir))
            self.assertNotEqual(bad.returncode, 0)

    def test_resolves_runner_unit_by_working_directory_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner_dir = root / "actions-runner"
            systemd_dir = root / "systemd"
            runner_dir.mkdir()
            systemd_dir.mkdir()
            unit_name = "actions.runner.wlindley-forecast.agents-vm.service"
            (systemd_dir / unit_name).write_text(
                f"[Service]\nWorkingDirectory={runner_dir}\n",
                encoding="utf-8",
            )
            res = call("resolve_runner_service_unit", str(runner_dir), str(systemd_dir))
            self.assertEqual(res.returncode, 0)
            self.assertEqual(res.stdout.strip(), unit_name)

    def test_install_runner_restart_dropin_writes_conf_and_rejects_bad_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            systemd_dir = Path(tmp)
            unit_name = "actions.runner.wlindley-forecast.agents-vm.service"
            res = call("install_runner_restart_dropin", unit_name, str(systemd_dir))
            self.assertEqual(res.returncode, 0)
            conf = systemd_dir / f"{unit_name}.d" / "10-restart.conf"
            self.assertTrue(conf.is_file())
            self.assertEqual(conf.stat().st_mode & 0o777, 0o644)
            self.assertIn("Restart=always\n", conf.read_text(encoding="utf-8"))

            bad = call("install_runner_restart_dropin", "sshd.service", str(systemd_dir))
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
