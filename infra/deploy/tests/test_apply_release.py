"""Boundary tests for forecast_deploy.boundaries and apply_release."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from forecast_deploy.apply_release import ReleaseActivator
from forecast_deploy.boundaries import (
    CommandResult,
    acquire_deploy_lock,
    atomic_symlink_swap,
    atomic_write_text,
    read_current_release_id,
)
from forecast_deploy.models import DeployError, DeployPaths, UnitValidationError
from tests.fakes import DEFAULT_UNITS, FakeCommandRunner, SAMPLE_WEB_UNIT, create_staged_release


class BoundariesTest(unittest.TestCase):
    def test_atomic_symlink_swap_and_write_text_and_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            link = root / "current"
            atomic_symlink_swap("releases/20261208T010000Z-aaaaaaaaaaaa", link)
            self.assertEqual(read_current_release_id(link), "20261208T010000Z-aaaaaaaaaaaa")
            atomic_symlink_swap("releases/20261208T020000Z-bbbbbbbbbbbb", link)
            self.assertEqual(read_current_release_id(link), "20261208T020000Z-bbbbbbbbbbbb")

            cfg = root / "config.env"
            atomic_write_text(cfg, "hello\n", mode=0o640)
            self.assertEqual(cfg.read_text(encoding="utf-8"), "hello\n")
            self.assertEqual(os.stat(cfg).st_mode & 0o777, 0o640)

            lock = root / ".deploy.lock"
            with acquire_deploy_lock(lock):
                with self.assertRaises(DeployError):
                    with acquire_deploy_lock(lock):
                        pass


class ReleaseActivatorTest(unittest.TestCase):
    def _make_env(self, root: Path) -> tuple[DeployPaths, Path, Path, Path]:
        paths = DeployPaths(root / "opt")
        paths.releases_dir.mkdir(parents=True)
        paths.venvs_dir.mkdir(parents=True)
        systemd_dir = root / "systemd"
        systemd_dir.mkdir()
        etc_dir = root / "etc"
        etc_dir.mkdir()
        config_env = etc_dir / "config.env"
        config_env.write_text(
            "FORECAST_DATA_DIR=/var/lib/forecast-data\n"
            "FORECAST_BACKUP_BUCKET=gs://proj-forecast-data/\n"
            "PYTHONPATH=/opt/forecast-data/app\n",
            encoding="utf-8",
        )
        secret_env = etc_dir / "env"
        secret_env.write_text("NZ_EMI_API_KEY=secret123\n", encoding="utf-8")
        return paths, systemd_dir, config_env, secret_env

    def test_activates_swaps_symlinks_syncs_units_and_refreshes_config_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, systemd_dir, config_env, secret_env = self._make_env(Path(tmp))
            (systemd_dir / "sshd.service").write_text("[Unit]\nDescription=ssh\n", encoding="utf-8")
            (systemd_dir / "forecast-data-obsolete.service").write_text("[Unit]\n", encoding="utf-8")
            create_staged_release(paths, "20261208T010000Z-aaaaaaaaaaaa")
            runner = FakeCommandRunner()
            activator = ReleaseActivator(paths, runner, systemd_dir=systemd_dir, config_env_path=config_env)

            summary = activator.activate("20261208T010000Z-aaaaaaaaaaaa")

            self.assertEqual(summary.release_id, "20261208T010000Z-aaaaaaaaaaaa")
            self.assertIsNone(summary.previous_release_id)
            self.assertEqual(set(summary.installed_units), set(DEFAULT_UNITS))
            self.assertEqual(summary.removed_units, ("forecast-data-obsolete.service",))
            self.assertEqual(summary.restarted_timers, ("forecast-data-poll-heatpump.timer",))
            self.assertTrue(summary.config_updated)
            self.assertEqual(os.readlink(paths.current_link), "releases/20261208T010000Z-aaaaaaaaaaaa")
            self.assertEqual(os.readlink(paths.app_compat_link), "current")
            self.assertEqual(os.readlink(paths.venv_compat_link), "current/venv")
            self.assertTrue((systemd_dir / "sshd.service").is_file())
            self.assertFalse((systemd_dir / "forecast-data-obsolete.service").exists())
            self.assertIn("PYTHONPATH=/opt/forecast-data/current\n", config_env.read_text(encoding="utf-8"))
            self.assertIn("FORECAST_BACKUP_BUCKET=gs://proj-forecast-data\n", config_env.read_text(encoding="utf-8"))
            self.assertEqual(secret_env.read_text(encoding="utf-8"), "NZ_EMI_API_KEY=secret123\n")
            self.assertIn(("systemctl", "daemon-reload"), runner.calls)
            self.assertIn(("systemctl", "restart", "forecast-data-poll-heatpump.timer"), runner.calls)
            self.assertIn(("systemctl", "restart", "forecast-data-web.service"), runner.calls)

    def test_skips_unchanged_units_and_config_on_second_activate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, systemd_dir, config_env, _ = self._make_env(Path(tmp))
            create_staged_release(paths, "20261208T010000Z-aaaaaaaaaaaa")
            create_staged_release(paths, "20261208T020000Z-bbbbbbbbbbbb")
            runner = FakeCommandRunner()
            activator = ReleaseActivator(paths, runner, systemd_dir=systemd_dir, config_env_path=config_env)

            activator.activate("20261208T010000Z-aaaaaaaaaaaa")
            runner.calls.clear()
            summary2 = activator.activate("20261208T020000Z-bbbbbbbbbbbb")

            self.assertEqual(summary2.previous_release_id, "20261208T010000Z-aaaaaaaaaaaa")
            self.assertEqual(summary2.installed_units, ())
            self.assertEqual(summary2.restarted_timers, ())
            self.assertFalse(summary2.config_updated)
            self.assertNotIn(("systemctl", "restart", "forecast-data-poll-heatpump.timer"), runner.calls)
            self.assertIn(("systemctl", "restart", "forecast-data-web.service"), runner.calls)

    def test_rejects_traversal_and_invalid_units_before_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, systemd_dir, config_env, _ = self._make_env(Path(tmp))
            bad_web = SAMPLE_WEB_UNIT.replace("User=forecast-data", "User=root")
            create_staged_release(paths, "20261208T010000Z-aaaaaaaaaaaa", units={"forecast-data-web.service": bad_web})
            runner = FakeCommandRunner()
            activator = ReleaseActivator(paths, runner, systemd_dir=systemd_dir, config_env_path=config_env)

            with self.assertRaises(ValueError):
                activator.activate("../escape")
            with self.assertRaises(UnitValidationError):
                activator.activate("20261208T010000Z-aaaaaaaaaaaa")
            self.assertFalse(paths.current_link.exists())
            self.assertEqual(list(systemd_dir.iterdir()), [])
            self.assertEqual(runner.calls, [])

    def test_status_returns_systemctl_and_journal_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, systemd_dir, config_env, _ = self._make_env(Path(tmp))
            runner = FakeCommandRunner(
                lambda cmd, _env: CommandResult(3 if cmd[0] == "systemctl" else 0, f"out:{cmd[0]}", "")
            )
            activator = ReleaseActivator(paths, runner, systemd_dir=systemd_dir, config_env_path=config_env)
            output = activator.status()
            self.assertIn("out:systemctl", output)
            self.assertIn("out:journalctl", output)

    def test_rejects_venv_escaping_venvs_dir_and_propagates_systemctl_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, systemd_dir, config_env, _ = self._make_env(Path(tmp))
            rel = create_staged_release(paths, "20261208T010000Z-aaaaaaaaaaaa")
            (rel / "venv").unlink()
            (rel / "venv").symlink_to(Path(tmp))
            activator = ReleaseActivator(paths, FakeCommandRunner(), systemd_dir=systemd_dir, config_env_path=config_env)
            with self.assertRaises(DeployError):
                activator.activate("20261208T010000Z-aaaaaaaaaaaa")

            create_staged_release(paths, "20261208T020000Z-bbbbbbbbbbbb")
            failing = FakeCommandRunner(lambda cmd, _env: CommandResult(1, "", "boom") if "restart" in cmd else CommandResult(0, "", ""))
            activator2 = ReleaseActivator(paths, failing, systemd_dir=systemd_dir, config_env_path=config_env)
            with self.assertRaises(DeployError):
                activator2.activate("20261208T020000Z-bbbbbbbbbbbb")


if __name__ == "__main__":
    unittest.main()
