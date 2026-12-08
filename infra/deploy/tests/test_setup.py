"""Boundary and security-invariant tests for infra/deploy setup, workflow, and repo units."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from forecast_deploy.unit_validator import validate_release_units

DEPLOY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEPLOY_DIR.parents[1]
SETUP_SH = DEPLOY_DIR / "setup.sh"
WORKFLOW_TEMPLATE = DEPLOY_DIR / "deploy.yml.template"
REPO_SYSTEMD_DIR = REPO_ROOT / "infra" / "forecast-data" / "systemd"


class SetupScriptTest(unittest.TestCase):
    def test_setup_script_parses_and_passes_shellcheck(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SETUP_SH)], check=False).returncode, 0)
        if shutil.which("shellcheck"):
            res = subprocess.run(["shellcheck", "-x", SETUP_SH.name], cwd=DEPLOY_DIR, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout)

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


class RepoSystemdUnitsPolicyTest(unittest.TestCase):
    def test_real_forecast_data_systemd_units_pass_strict_validator(self) -> None:
        units = validate_release_units(REPO_SYSTEMD_DIR)
        names = {u.name for u in units}
        self.assertIn("forecast-data-web.service", names)
        self.assertGreaterEqual(len(units), 9)


class WorkflowTemplateSecurityTest(unittest.TestCase):
    def test_deploy_workflow_template_enforces_all_security_invariants(self) -> None:
        raw = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
        # Never allow pull_request triggers on a self-hosted deploy runner.
        non_comment = "\n".join(line for line in raw.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotRegex(non_comment, r"\bpull_request(_target)?\b")
        self.assertIn("runs-on: [self-hosted, forecast-deploy]", non_comment)
        self.assertIn("cancel-in-progress: false", non_comment)
        self.assertIn("contents: read", non_comment)
        self.assertIn("persist-credentials: false", non_comment)
        self.assertIn("github.event_name == 'workflow_dispatch' && github.actor == 'wlindley'", non_comment)
        self.assertIn("github.event_name == 'push' && github.ref == 'refs/heads/main'", non_comment)
        for path_glob in ("forecast_data/**", "requirements.txt", "infra/forecast-data/**"):
            self.assertIn(path_glob, non_comment)
        self.assertTrue(re.search(r"PYTHONPATH:\s*/usr/local/lib/forecast-deploy", non_comment))


if __name__ == "__main__":
    unittest.main()
