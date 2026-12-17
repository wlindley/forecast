from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck
from forecast_deploy.unit_validator import validate_release_units

DEPLOY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEPLOY_DIR.parents[1]
SETUP_SH = DEPLOY_DIR / "setup.sh"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "deploy.yml"
REPO_SYSTEMD_DIR = REPO_ROOT / "infra" / "forecast-data" / "systemd"


def _source_and_run(cmd: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "{SETUP_SH}" && {cmd}'],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


class SetupScriptTest(unittest.TestCase):
    def test_setup_script_parses_and_passes_shellcheck(self) -> None:
        assert_bash_syntax_and_shellcheck(self, [SETUP_SH])

    def test_setup_rejects_unexpected_args_and_non_root(self) -> None:
        extra = subprocess.run(["bash", str(SETUP_SH), "unexpected"], capture_output=True, text=True, check=False)
        self.assertEqual(extra.returncode, 2)
        self.assertIn("usage: setup.sh", extra.stderr)
        if os.geteuid() != 0:
            non_root = subprocess.run(["bash", str(SETUP_SH)], capture_output=True, text=True, check=False)
            self.assertEqual(non_root.returncode, 1)
            self.assertIn("must be run as root", non_root.stderr)

    def test_setup_enforces_isolated_python_and_visudo_checked_sudoers(self) -> None:
        raw = SETUP_SH.read_text(encoding="utf-8")
        self.assertIn("#!/usr/bin/python3 -I", raw)
        self.assertIn("visudo -cf", raw)
        self.assertIn("DEPLOY_USER=forecast-deploy", raw)
        self.assertIn("APPLY_BIN=/usr/local/libexec/forecast-deploy-apply", raw)
        self.assertIn("${DEPLOY_USER} ALL=(root) NOPASSWD: ${APPLY_BIN} activate *", raw)
        self.assertIn("${DEPLOY_USER} ALL=(root) NOPASSWD: ${APPLY_BIN} status", raw)
        self.assertIn('runuser -u "${DEPLOY_USER}"', raw)
        self.assertIn("sha256sum -c", raw)
        self.assertIn("forecast_common", raw)
        self.assertIn("forecasting", raw)

    def test_runner_arch_maps_linux_architectures_and_rejects_unknown(self) -> None:
        self.assertEqual(_source_and_run("runner_arch x86_64").stdout.strip(), "x64")
        self.assertEqual(_source_and_run("runner_arch aarch64").stdout.strip(), "arm64")
        self.assertEqual(_source_and_run("runner_arch arm64").stdout.strip(), "arm64")
        bad = _source_and_run("runner_arch sparc64")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("unsupported architecture", bad.stderr)

    def test_parse_runner_release_extracts_verified_github_asset_and_rejects_bad(self) -> None:
        sha = "a" * 64
        url = "https://github.com/actions/runner/releases/download/v2.338.2/actions-runner-linux-x64-2.338.2.tar.gz"
        payload = json.dumps({"assets": [
            {"name": "actions-runner-osx-x64-2.338.2.tar.gz", "browser_download_url": url, "digest": f"sha256:{sha}"},
            {"name": "actions-runner-linux-x64-2.338.2.tar.gz", "browser_download_url": url, "digest": f"sha256:{sha}"},
        ]})
        ok = _source_and_run("parse_runner_release x64", payload)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(ok.stdout.strip(), f"{url}\t{sha}")

        self.assertNotEqual(_source_and_run("parse_runner_release arm64", payload).returncode, 0)
        bad_url = json.dumps({"assets": [{
            "name": "actions-runner-linux-x64-2.338.2.tar.gz",
            "browser_download_url": "https://evil.example/runner.tar.gz",
            "digest": f"sha256:{sha}",
        }]})
        self.assertNotEqual(_source_and_run("parse_runner_release x64", bad_url).returncode, 0)
        bad_sha = json.dumps({"assets": [{
            "name": "actions-runner-linux-x64-2.338.2.tar.gz",
            "browser_download_url": url,
            "digest": "sha256:not-hex",
        }]})
        self.assertNotEqual(_source_and_run("parse_runner_release x64", bad_sha).returncode, 0)

    def test_next_step_message_omits_registration_prompt_when_runner_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unconfigured = _source_and_run(f'next_step_message "{tmp}"')
            self.assertEqual(unconfigured.returncode, 0, unconfigured.stderr)
            self.assertIn("Next: register the GitHub runner", unconfigured.stdout)
            (Path(tmp) / ".runner").write_text("{}\n", encoding="utf-8")
            configured = _source_and_run(f'next_step_message "{tmp}"')
            self.assertEqual(configured.returncode, 0, configured.stderr)
            self.assertIn("already registered", configured.stdout)
            self.assertNotIn("Next: register", configured.stdout)

    def test_ensure_venv_pth_writes_pth_and_fails_when_site_packages_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / "venv"
            missing = _source_and_run(f'ensure_venv_pth "{venv}" "/opt/forecast-data/current"')
            self.assertNotEqual(missing.returncode, 0)
            site_dir = venv / "lib" / "python3.12" / "site-packages"
            site_dir.mkdir(parents=True)
            ok = _source_and_run(f'ensure_venv_pth "{venv}" "/opt/forecast-data/current"')
            self.assertEqual(ok.returncode, 0, ok.stderr)
            pth = site_dir / "forecast_current.pth"
            self.assertEqual(pth.read_text(encoding="utf-8"), "/opt/forecast-data/current\n")
            self.assertEqual(os.stat(pth).st_mode & 0o777, 0o644)


class RepoSystemdUnitsPolicyTest(unittest.TestCase):
    def test_real_forecast_data_systemd_units_pass_strict_validator(self) -> None:
        units = validate_release_units(REPO_SYSTEMD_DIR)
        names = {u.name for u in units}
        self.assertIn("forecast-data-web.service", names)
        self.assertIn("forecast-data-forecast.service", names)
        self.assertIn("forecast-data-forecast.timer", names)
        self.assertIn("forecast-data-promote.service", names)
        self.assertIn("forecast-data-promote.timer", names)
        self.assertGreaterEqual(len(units), 13)


class DeployWorkflowSecurityTest(unittest.TestCase):
    def test_live_deploy_workflow_enforces_all_security_invariants(self) -> None:
        raw = WORKFLOW_PATH.read_text(encoding="utf-8")
        non_comment = "\n".join(line for line in raw.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotRegex(non_comment, r"\bpull_request(_target)?\b")
        self.assertIn("runs-on: [self-hosted, forecast-deploy]", non_comment)
        self.assertIn("cancel-in-progress: false", non_comment)
        self.assertIn("contents: read", non_comment)
        self.assertIn("persist-credentials: false", non_comment)
        self.assertIn("github.event_name == 'workflow_dispatch' && github.actor == 'wlindley'", non_comment)
        self.assertIn("github.event_name == 'push' && github.ref == 'refs/heads/main'", non_comment)
        for path_glob in (
            "forecast_common/**",
            "forecast_data/**",
            "forecasting/**",
            "requirements.txt",
            "infra/forecast-data/**",
        ):
            self.assertIn(path_glob, non_comment)
        self.assertIn("bash infra/workflows/deploy.sh", non_comment)
        deploy_script = (REPO_ROOT / "infra" / "workflows" / "deploy.sh").read_text(encoding="utf-8")
        self.assertIn('PYTHONPATH="/usr/local/lib/forecast-deploy"', deploy_script)


if __name__ == "__main__":
    unittest.main()
