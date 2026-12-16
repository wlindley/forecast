import os
import subprocess
import tempfile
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


class HardeningBehaviorTest(unittest.TestCase):
    def _write_fake_bin(self, bin_dir: Path, name: str, body: str) -> None:
        script = bin_dir / name
        script.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{body}\n", encoding="utf-8")
        script.chmod(0o755)

    def test_configure_swap_allocates_once_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log_file = root / "calls.log"
            active_file = root / "swaps"
            swapfile = root / "swapfile"
            fstab = root / "fstab"
            sysctl_file = root / "sysctl.d" / "99-agents-vm-swap.conf"
            fstab.write_text("", encoding="utf-8")

            self._write_fake_bin(bin_dir, "fallocate", f'echo "fallocate $*" >> "{log_file}"; : > "$3"')
            self._write_fake_bin(bin_dir, "mkswap", f'echo "mkswap $*" >> "{log_file}"')
            self._write_fake_bin(
                bin_dir, "swapon",
                f'if [[ "${{1:-}}" == "--show=NAME" ]]; then cat "{active_file}" 2>/dev/null || true; '
                f'else echo "swapon $*" >> "{log_file}"; echo "$1" >> "{active_file}"; fi',
            )
            self._write_fake_bin(bin_dir, "sysctl", f'echo "sysctl $*" >> "{log_file}"')

            cmd = (
                f'source "{VM_DIR / "bootstrap.sh"}"; '
                f'SWAPFILE="{swapfile}"; SWAP_SIZE_MIB=2048; '
                f'SWAP_FSTAB_FILE="{fstab}"; SWAP_SYSCTL_FILE="{sysctl_file}"; '
                'configure_swap; configure_swap'
            )
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(swapfile.stat().st_mode & 0o777, 0o600)
            self.assertEqual(sysctl_file.read_text(encoding="utf-8"), "vm.swappiness=10\n")
            self.assertEqual(
                fstab.read_text(encoding="utf-8").splitlines(),
                [f"{swapfile} none swap sw 0 0"],
            )
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls.count(f"fallocate -l 2048M {swapfile}"), 1)
            self.assertEqual(calls.count(f"mkswap {swapfile}"), 1)
            self.assertEqual(calls.count(f"swapon {swapfile}"), 1)
            self.assertEqual(calls.count("sysctl -w vm.swappiness=10"), 2)

    def test_configure_runner_restart_installs_dropin_and_recovers_failed_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            home_dir = root / "home"
            runner_dir = home_dir / "actions-runner"
            systemd_dir = root / "systemd"
            runner_dir.mkdir(parents=True)
            systemd_dir.mkdir()
            unit_name = "actions.runner.wlindley-forecast.agents-vm.service"
            (systemd_dir / unit_name).write_text("[Service]\n", encoding="utf-8")
            (runner_dir / ".service").write_text(f"{unit_name}\n", encoding="utf-8")
            log_file = root / "systemctl.log"

            self._write_fake_bin(
                bin_dir, "systemctl",
                f'echo "systemctl $*" >> "{log_file}"; '
                'if [[ "${1:-}" == "is-failed" ]]; then exit 0; fi; exit 0',
            )

            cmd = (
                f'source "{VM_DIR / "add-agent.sh"}"; '
                f'resolve_runner_service_unit() {{ printf "%s\\n" "{unit_name}"; }}; '
                f'install_runner_restart_dropin() {{ command_unit=$1; '
                f'source "{VM_DIR / "lib.sh"}"; '
                f'install_runner_restart_dropin "$command_unit" "{systemd_dir}"; }}; '
                f'configure_runner_restart "{home_dir}"'
            )
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            conf = systemd_dir / f"{unit_name}.d" / "10-restart.conf"
            self.assertTrue(conf.is_file())
            self.assertIn("Restart=always\n", conf.read_text(encoding="utf-8"))
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertIn("systemctl daemon-reload", calls)
            self.assertIn(f"systemctl enable {unit_name}", calls)
            self.assertIn(f"systemctl reset-failed {unit_name}", calls)
            self.assertIn(f"systemctl start {unit_name}", calls)


if __name__ == "__main__":
    unittest.main()
