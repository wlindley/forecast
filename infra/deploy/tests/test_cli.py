"""Boundary tests for forecast_deploy.apply_cli and forecast_deploy.cli."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from forecast_deploy import apply_cli, cli
from forecast_deploy.apply_release import ReleaseActivator
from forecast_deploy.boundaries import CommandResult, HttpResponse, atomic_symlink_swap
from forecast_deploy.deployer import Deployer
from forecast_deploy.models import DeployPaths, HealthConfig
from tests.fakes import DEFAULT_UNITS, FakeClock, FakeCommandRunner, FakeHttpClient, create_staged_release


class ApplyCliTest(unittest.TestCase):
    def _make_activator(self, root: Path) -> tuple[DeployPaths, ReleaseActivator]:
        paths = DeployPaths(root / "opt")
        paths.releases_dir.mkdir(parents=True)
        paths.venvs_dir.mkdir(parents=True)
        systemd_dir = root / "systemd"
        systemd_dir.mkdir()
        config_env = root / "config.env"
        config_env.write_text("FORECAST_BACKUP_BUCKET=gs://proj-data\n", encoding="utf-8")
        runner = FakeCommandRunner(lambda cmd, _env: CommandResult(0, f"ran:{cmd[0]}", ""))
        return paths, ReleaseActivator(paths, runner, systemd_dir=systemd_dir, config_env_path=config_env)

    def test_activate_and_status_succeed_and_print_structured_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths, activator = self._make_activator(Path(tmp))
            create_staged_release(paths, "20261208T010000Z-aaaaaaaaaaaa")
            buf = io.StringIO()
            rc = apply_cli.main(["activate", "20261208T010000Z-aaaaaaaaaaaa"], activator=activator, stream=buf)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["release_id"], "20261208T010000Z-aaaaaaaaaaaa")

            buf2 = io.StringIO()
            rc2 = apply_cli.main(["status"], activator=activator, stream=buf2)
            self.assertEqual(rc2, 0)
            self.assertIn("ran:systemctl", buf2.getvalue())

    def test_rejects_bad_release_id_extra_flags_and_missing_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, activator = self._make_activator(Path(tmp))
            for bad_argv in (
                [],
                ["activate"],
                ["activate", "../escape"],
                ["activate", "20261208T010000Z-aaaaaaaaaaaa", "--root", "/tmp"],
                ["status", "extra"],
            ):
                with self.subTest(argv=bad_argv):
                    buf = io.StringIO()
                    self.assertEqual(apply_cli.main(bad_argv, activator=activator, stream=buf), 2)

            buf = io.StringIO()
            rc = apply_cli.main(["activate", "20261208T010000Z-aaaaaaaaaaaa"], activator=activator, stream=buf)
            self.assertEqual(rc, 1)


class DeployCliTest(unittest.TestCase):
    def _make_checkout(self, root: Path) -> Path:
        src = root / "src"
        (src / "forecast_data" / "web").mkdir(parents=True)
        (src / "requirements.txt").write_text("duckdb==1.0.0\n", encoding="utf-8")
        sd = src / "infra" / "forecast-data" / "systemd"
        sd.mkdir(parents=True)
        for name, content in DEFAULT_UNITS.items():
            (sd / name).write_text(content, encoding="utf-8")
        return src

    def test_deploy_list_and_rollback_cli_commands_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = self._make_checkout(root)
            create_staged_release(paths, "20261208T010000Z-111111111111")
            atomic_symlink_swap("releases/20261208T010000Z-111111111111", paths.current_link)

            def _handle(cmd: tuple[str, ...], _env: object) -> CommandResult:
                if "activate" in cmd:
                    atomic_symlink_swap(f"releases/{cmd[-1]}", paths.current_link)
                return CommandResult(0, "", "")

            runner = FakeCommandRunner(_handle)
            http = FakeHttpClient([HttpResponse(200, '{"status":"ok"}')])
            clock = FakeClock()

            seen_hcfgs: list[HealthConfig] = []

            def _factory(p: DeployPaths, hcfg: HealthConfig, keep: int) -> Deployer:
                seen_hcfgs.append(hcfg)
                return Deployer(p, runner, http, clock, health_cfg=hcfg, keep_releases=keep)

            buf = io.StringIO()
            rc = cli.main(
                ["deploy", "--source", str(src), "--sha", "a1b2c3d4e5f6" + "0" * 28, "--root", str(paths.root)],
                deployer_factory=_factory, stream=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertTrue(json.loads(buf.getvalue())["ok"])
            self.assertEqual(seen_hcfgs[0].url, "http://127.0.0.1:8080/api/health?mode=liveness")
            self.assertEqual(seen_hcfgs[0].request_timeout_seconds, 15.0)
            self.assertEqual(http.urls[-1], "http://127.0.0.1:8080/api/health?mode=liveness")

            buf_list = io.StringIO()
            rc_list = cli.main(["list-releases", "--root", str(paths.root)], deployer_factory=_factory, stream=buf_list)
            self.assertEqual(rc_list, 0)
            self.assertIn("20261208T040000Z-a1b2c3d4e5f6", buf_list.getvalue())

            buf_rb = io.StringIO()
            rc_rb = cli.main(["rollback", "--root", str(paths.root)], deployer_factory=_factory, stream=buf_rb)
            self.assertEqual(rc_rb, 0)
            self.assertEqual(json.loads(buf_rb.getvalue())["release_id"], "20261208T010000Z-111111111111")

            # Validation error -> exit 2; failed health -> exit 1.
            self.assertEqual(cli.main(["deploy", "--source", str(src), "--sha", "bad", "--root", str(paths.root)],
                                      deployer_factory=_factory, stream=io.StringIO()), 2)
            fail_http = FakeHttpClient([HttpResponse(500, "boom")])
            rc_fail = cli.main(
                ["rollback", "--to", "20261208T010000Z-111111111111", "--root", str(paths.root), "--health-timeout", "1"],
                deployer_factory=lambda p, h, k: Deployer(p, runner, fail_http, FakeClock(), health_cfg=h, keep_releases=k),
                stream=io.StringIO(),
            )
            self.assertEqual(rc_fail, 1)

    def test_deploy_validation_error_prints_drift_hint_with_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            installed = root / "installed"
            installed.mkdir()
            (installed / "unit_validator.py").write_text("old\n", encoding="utf-8")
            src = self._make_checkout(root)
            (src / "infra" / "forecast-data" / "systemd" / "forecast-data-web.service").write_text(
                "[Unit]\n", encoding="utf-8",
            )
            pkg = src / "infra" / "deploy" / "forecast_deploy"
            pkg.mkdir(parents=True)
            (pkg / "unit_validator.py").write_text("new\n", encoding="utf-8")

            buf = io.StringIO()
            rc = cli.main(
                ["deploy", "--source", str(src), "--sha", "a1b2c3d4e5f6" + "0" * 28, "--root", str(paths.root)],
                deployer_factory=lambda p, h, k: Deployer(
                    p, FakeCommandRunner(), FakeHttpClient([]), FakeClock(),
                    health_cfg=h, keep_releases=k, installed_pkg_dir=installed,
                ),
                stream=buf,
            )
            self.assertEqual(rc, 2)
            self.assertIn("Validation error:", buf.getvalue())
            self.assertIn("sudo bash infra/deploy/setup.sh", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
