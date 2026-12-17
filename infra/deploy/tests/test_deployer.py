from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forecast_deploy.boundaries import CommandResult, HttpResponse, acquire_deploy_lock, atomic_symlink_swap
from forecast_deploy.deployer import Deployer, ensure_venv_pth
from forecast_deploy.models import DeployError, DeployPaths, HealthConfig, UnitValidationError
from tests.fakes import DEFAULT_UNITS, FakeClock, FakeCommandRunner, FakeHttpClient, create_staged_release

SHA_A = "a1b2c3d4e5f6" + "0" * 28
SHA_B = "b2c3d4e5f601" + "0" * 28


def _make_checkout(
    root: Path,
    requirements: str = "duckdb==1.0.0\n",
    units: dict[str, str] = DEFAULT_UNITS,
    *,
    include_common: bool = True,
    include_forecasting: bool = True,
) -> Path:
    src = root / "checkout"
    (src / "forecast_data" / "web").mkdir(parents=True, exist_ok=True)
    (src / "forecast_data" / "__init__.py").write_text("", encoding="utf-8")
    (src / "forecast_data" / "cli.py").write_text("", encoding="utf-8")
    (src / "forecast_data" / "web" / "app.py").write_text("", encoding="utf-8")
    if include_common:
        (src / "forecast_common").mkdir(parents=True, exist_ok=True)
        (src / "forecast_common" / "__init__.py").write_text("", encoding="utf-8")
        (src / "forecast_common" / "clock.py").write_text("", encoding="utf-8")
    if include_forecasting:
        (src / "forecasting").mkdir(parents=True, exist_ok=True)
        (src / "forecasting" / "__init__.py").write_text("", encoding="utf-8")
        (src / "forecasting" / "cli.py").write_text("", encoding="utf-8")
    (src / "requirements.txt").write_text(requirements, encoding="utf-8")
    sd = src / "infra" / "forecast-data" / "systemd"
    sd.mkdir(parents=True, exist_ok=True)
    for name, content in units.items():
        (sd / name).write_text(content, encoding="utf-8")
    return src


def _venv_creating_handler(paths: DeployPaths, *, smoke_rc: int = 0, activate_rc: int = 0):
    def _handle(cmd: tuple[str, ...], _env: object) -> CommandResult:
        if len(cmd) >= 4 and cmd[1:3] == ("-m", "venv"):
            venv_dir = Path(cmd[3])
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            (venv_dir / "lib" / "python3.12" / "site-packages").mkdir(parents=True, exist_ok=True)
            (venv_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
            (venv_dir / "bin" / "pip").write_text("#!/bin/sh\n", encoding="utf-8")
            return CommandResult(0, "", "")
        if len(cmd) >= 2 and cmd[1] == "-c":
            return CommandResult(smoke_rc, "", "ImportError: boom" if smoke_rc else "")
        if "activate" in cmd:
            if activate_rc != 0:
                return CommandResult(activate_rc, "", "activate failed")
            atomic_symlink_swap(f"releases/{cmd[-1]}", paths.current_link)
            return CommandResult(0, "activated", "")
        if "status" in cmd:
            return CommandResult(0, "journal: web failed", "")
        return CommandResult(0, "", "")
    return _handle


class DeployerTest(unittest.TestCase):
    def test_happy_path_stages_builds_venv_smoke_checks_activates_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root, requirements="duckdb==1.2.0\n")
            for idx, rid in enumerate((
                "20261208T010000Z-111111111111",
                "20261208T020000Z-222222222222",
                "20261208T030000Z-333333333333",
            )):
                create_staged_release(paths, rid, requirements=f"pkg=={idx}\n")
            atomic_symlink_swap("releases/20261208T030000Z-333333333333", paths.current_link)

            runner = FakeCommandRunner(_venv_creating_handler(paths))
            http = FakeHttpClient([OSError("conn refused"), HttpResponse(200, '{"status": "ok"}')])
            clock = FakeClock()
            deployer = Deployer(
                paths, runner, http, clock,
                health_cfg=HealthConfig(timeout_seconds=10, interval_seconds=1, request_timeout_seconds=2),
                keep_releases=2,
            )

            outcome = deployer.deploy(src, SHA_A)

            self.assertTrue(outcome.ok)
            self.assertEqual(outcome.release_id, "20261208T040000Z-a1b2c3d4e5f6")
            self.assertEqual(outcome.previous_release_id, "20261208T030000Z-333333333333")
            rel_dir = paths.releases_dir / outcome.release_id
            self.assertTrue((rel_dir / "forecast_common" / "clock.py").is_file())
            self.assertTrue((rel_dir / "forecasting" / "cli.py").is_file())
            smoke_calls = [c for c in runner.calls if len(c) >= 3 and c[1] == "-c"]
            self.assertEqual(len(smoke_calls), 1)
            self.assertIn("forecast_common", smoke_calls[0][2])
            self.assertIn("forecasting.cli", smoke_calls[0][2])
            meta = json.loads((rel_dir / "release.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["sha"], SHA_A)
            req_hash = hashlib.sha256(b"duckdb==1.2.0\n").hexdigest()[:16]
            venv_dir = paths.venv_dir(req_hash)
            self.assertTrue((venv_dir / ".ready").is_file())
            pth = venv_dir / "lib" / "python3.12" / "site-packages" / "forecast_current.pth"
            self.assertEqual(pth.read_text(encoding="utf-8"), f"{paths.current_link}\n")
            self.assertEqual(deployer.list_releases(), (outcome.release_id, "20261208T030000Z-333333333333"))
            self.assertEqual(len(list(paths.venvs_dir.iterdir())), 2)
            self.assertEqual(clock.sleeps, [1])

    def test_reuses_ready_venv_and_rebuilds_incomplete_venv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            reqs = "duckdb==1.0.0\n"
            req_hash = hashlib.sha256(reqs.encode()).hexdigest()[:16]
            src = _make_checkout(root, requirements=reqs)
            venv_dir = paths.venv_dir(req_hash)
            (venv_dir / "bin").mkdir(parents=True)
            (venv_dir / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
            (venv_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
            (venv_dir / ".ready").write_text("ok\n", encoding="utf-8")

            runner = FakeCommandRunner(_venv_creating_handler(paths))
            deployer = Deployer(paths, runner, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), FakeClock())
            self.assertTrue(deployer.deploy(src, SHA_A).ok)
            self.assertFalse(any("-m" in c and "venv" in c for c in runner.calls))
            pth = venv_dir / "lib" / "python3.12" / "site-packages" / "forecast_current.pth"
            self.assertEqual(pth.read_text(encoding="utf-8"), f"{paths.current_link}\n")

            (venv_dir / ".ready").unlink()
            runner2 = FakeCommandRunner(_venv_creating_handler(paths))
            clock2 = FakeClock()
            clock2.sleep(5)
            deployer2 = Deployer(paths, runner2, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), clock2)
            self.assertTrue(deployer2.deploy(src, SHA_B).ok)
            self.assertTrue(any("-m" in c and "venv" in c for c in runner2.calls))
            self.assertTrue((venv_dir / ".ready").is_file())
            self.assertEqual(pth.read_text(encoding="utf-8"), f"{paths.current_link}\n")

    def test_smoke_failure_and_bad_units_abort_before_sudo_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root)
            runner = FakeCommandRunner(_venv_creating_handler(paths, smoke_rc=1))
            deployer = Deployer(paths, runner, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), FakeClock())
            outcome = deployer.deploy(src, SHA_A)
            self.assertFalse(outcome.ok)
            self.assertFalse(any("activate" in c for c in runner.calls))
            self.assertEqual(deployer.list_releases(), ())

            bad_src = _make_checkout(root / "bad", units={"forecast-data-web.service": "[Unit]\n"})
            with self.assertRaises(UnitValidationError):
                deployer.deploy(bad_src, SHA_B)

    def test_health_failure_triggers_auto_rollback_and_handles_first_deploy_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root)
            prev_id = "20261208T010000Z-111111111111"
            create_staged_release(paths, prev_id)
            atomic_symlink_swap(f"releases/{prev_id}", paths.current_link)

            runner = FakeCommandRunner(_venv_creating_handler(paths))
            http = FakeHttpClient([HttpResponse(500, "err"), HttpResponse(500, "err"), HttpResponse(200, '{"status":"ok"}')])
            deployer = Deployer(
                paths, runner, http, FakeClock(),
                health_cfg=HealthConfig(timeout_seconds=1.5, interval_seconds=1.0, request_timeout_seconds=1.0),
            )
            outcome = deployer.deploy(src, SHA_A)

            self.assertFalse(outcome.ok)
            self.assertTrue(outcome.rolled_back)
            self.assertTrue(outcome.rollback_healthy)
            self.assertIn("journal: web failed", outcome.diagnostics)
            self.assertEqual(os.readlink(paths.current_link), f"releases/{prev_id}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root)
            runner = FakeCommandRunner(_venv_creating_handler(paths))
            deployer = Deployer(
                paths, runner, FakeHttpClient([HttpResponse(500, "err")]), FakeClock(),
                health_cfg=HealthConfig(timeout_seconds=1.0, interval_seconds=1.0, request_timeout_seconds=1.0),
            )
            outcome = deployer.deploy(src, SHA_A)
            self.assertFalse(outcome.ok)
            self.assertFalse(outcome.rolled_back)
            self.assertIsNone(outcome.rollback_healthy)

    def test_lock_contention_and_explicit_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root)
            create_staged_release(paths, "20261208T010000Z-111111111111")
            create_staged_release(paths, "20261208T020000Z-222222222222")
            atomic_symlink_swap("releases/20261208T020000Z-222222222222", paths.current_link)

            runner = FakeCommandRunner(_venv_creating_handler(paths))
            deployer = Deployer(paths, runner, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), FakeClock())

            with acquire_deploy_lock(paths.lock_file):
                with self.assertRaises(DeployError):
                    deployer.deploy(src, SHA_A)

            rb = deployer.rollback()
            self.assertTrue(rb.ok)
            self.assertEqual(rb.release_id, "20261208T010000Z-111111111111")
            self.assertEqual(os.readlink(paths.current_link), "releases/20261208T010000Z-111111111111")

    def test_stages_cleanly_when_optional_packages_are_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            src = _make_checkout(root, include_common=False, include_forecasting=False)
            runner = FakeCommandRunner(_venv_creating_handler(paths))
            deployer = Deployer(paths, runner, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), FakeClock())
            outcome = deployer.deploy(src, SHA_A)
            self.assertTrue(outcome.ok)
            rel_dir = paths.releases_dir / outcome.release_id
            self.assertFalse((rel_dir / "forecast_common").exists())
            self.assertFalse((rel_dir / "forecasting").exists())
            smoke_calls = [c for c in runner.calls if len(c) >= 3 and c[1] == "-c"]
            self.assertNotIn("forecast_common", smoke_calls[0][2])
            self.assertNotIn("forecasting", smoke_calls[0][2])

    def test_validation_failure_emits_drift_hint_only_when_helper_differs_and_never_blocks_valid_deploy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            installed = root / "installed"
            installed.mkdir()
            (installed / "unit_validator.py").write_text("old\n", encoding="utf-8")

            runner = FakeCommandRunner(_venv_creating_handler(paths))
            deployer = Deployer(
                paths, runner, FakeHttpClient([HttpResponse(200, '{"status":"ok"}')]), FakeClock(),
                installed_pkg_dir=installed,
            )

            drifted_bad = _make_checkout(root / "drifted_bad", units={"forecast-data-web.service": "[Unit]\n"})
            pkg_dir = drifted_bad / "infra" / "deploy" / "forecast_deploy"
            pkg_dir.mkdir(parents=True)
            (pkg_dir / "unit_validator.py").write_text("new\n", encoding="utf-8")
            with self.assertRaises(UnitValidationError) as drifted_ctx:
                deployer.deploy(drifted_bad, SHA_A)
            self.assertIn("sudo bash infra/deploy/setup.sh", str(drifted_ctx.exception))
            self.assertIn("unit_validator.py", str(drifted_ctx.exception))

            (pkg_dir / "unit_validator.py").write_text("old\n", encoding="utf-8")
            with self.assertRaises(UnitValidationError) as matched_ctx:
                deployer.deploy(drifted_bad, SHA_A)
            self.assertNotIn("setup.sh", str(matched_ctx.exception))

            drifted_ok = _make_checkout(root / "drifted_ok")
            ok_pkg = drifted_ok / "infra" / "deploy" / "forecast_deploy"
            ok_pkg.mkdir(parents=True)
            (ok_pkg / "unit_validator.py").write_text("older-sha\n", encoding="utf-8")
            self.assertTrue(deployer.deploy(drifted_ok, SHA_B).ok)

    def test_check_health_clamps_request_timeout_to_remaining_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = DeployPaths(Path(tmp) / "opt")
            clock1 = FakeClock()
            http1 = FakeHttpClient(
                [TimeoutError("timed out"), HttpResponse(200, '{"status":"ok"}')],
                on_get=lambda _u, t: clock1.sleep(t) if len(http1.timeouts) == 1 else None,
            )
            d1 = Deployer(
                paths, FakeCommandRunner(), http1, clock1,
                health_cfg=HealthConfig(timeout_seconds=30.0, interval_seconds=1.0, request_timeout_seconds=15.0),
            )
            out1 = d1.check_health()
            self.assertTrue(out1.healthy)
            self.assertEqual(http1.timeouts, [15.0, 14.0])

            clock2 = FakeClock()
            durations = iter((3.0, 1.0))
            http2 = FakeHttpClient(
                [TimeoutError("slow"), TimeoutError("slow")],
                on_get=lambda _u, _t: clock2.sleep(next(durations)),
            )
            d2 = Deployer(
                paths, FakeCommandRunner(), http2, clock2,
                health_cfg=HealthConfig(timeout_seconds=5.0, interval_seconds=1.0, request_timeout_seconds=15.0),
            )
            out2 = d2.check_health()
            self.assertFalse(out2.healthy)
            self.assertEqual(out2.attempts, 2)
            self.assertEqual(http2.timeouts, [5.0, 1.0])

    def test_venv_pth_allows_importing_current_without_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DeployPaths(root / "opt")
            rel_dir = paths.releases_dir / "20261208T010000Z-111111111111"
            (rel_dir / "forecast_data").mkdir(parents=True)
            (rel_dir / "forecast_data" / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
            atomic_symlink_swap("releases/20261208T010000Z-111111111111", paths.current_link)
            venv_dir = paths.venv_dir("0123456789abcdef")
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)], check=True)
            ensure_venv_pth(venv_dir, paths.current_link)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc = subprocess.run(
                [str(venv_dir / "bin" / "python"), "-c", "import forecast_data; print(forecast_data.VALUE)"],
                cwd=str(root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "42")


if __name__ == "__main__":
    unittest.main()
