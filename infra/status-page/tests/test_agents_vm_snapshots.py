"""Contract, security-invariant, and installer tests for `agents-vm-snapshots.yml`."""
from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

INFRA_DIR = Path(__file__).resolve().parents[1]
WORKFLOW_TEMPLATE = INFRA_DIR / "agents-vm-snapshots.yml"
INSTALL_SCRIPT = INFRA_DIR / "install-agents-vm-snapshots.sh"


def _strip_comments(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _run_install(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(INSTALL_SCRIPT), *args],
        capture_output=True, text=True, check=False,
    )


class AgentsVmSnapshotsTemplateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
        self.text = _strip_comments(self.raw)

    def test_valid_yaml_when_pyyaml_available(self) -> None:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            self.skipTest("PyYAML not installed")
        parsed = yaml.safe_load(self.raw)
        self.assertIsInstance(parsed, dict)
        self.assertIn("publish", parsed["jobs"])

    def test_triggers_security_and_least_privilege_invariants(self) -> None:
        self.assertIsNone(re.search(r"\bpull_request(_target)?\b", self.text))
        self.assertRegex(self.text, r'cron:\s*["\']30 10 \* \* \*["\']')
        self.assertIn("workflow_dispatch:", self.text)
        self.assertIn("if: github.ref == 'refs/heads/main'", self.text)
        self.assertIn("runs-on: [self-hosted, forecast-agent]", self.text)
        self.assertIn("contents: write", self.text)
        self.assertIn("actions: read", self.text)
        self.assertIn("group: status-data-publish", self.text)
        self.assertIn("cancel-in-progress: false", self.text)
        self.assertIn("timeout-minutes:", self.text)

    def test_collects_all_three_sections_via_loopback_and_pushes_history(self) -> None:
        fragments = [
            "git fetch --depth 1 origin refs/heads/status-data",
            "python3 -m status_page import-external",
            "--section active_model",
            "http://127.0.0.1:8080/api/snapshots/active_model",
            "--section pipeline_health",
            "http://127.0.0.1:8080/api/snapshots/pipeline_health",
            "python3 -m status_page collect-ops-harness",
            "bash infra/status-page/push_history.sh",
            "--branch status-data",
        ]
        positions = {}
        for frag in fragments:
            idx = self.text.find(frag)
            self.assertNotEqual(idx, -1, f"Missing expected fragment: {frag!r}")
            positions[frag] = idx
        self.assertLess(positions["git fetch --depth 1 origin refs/heads/status-data"], positions["--section active_model"])
        self.assertLess(positions["--section active_model"], positions["bash infra/status-page/push_history.sh"])
        self.assertLess(positions["--section pipeline_health"], positions["bash infra/status-page/push_history.sh"])
        self.assertLess(positions["python3 -m status_page collect-ops-harness"], positions["bash infra/status-page/push_history.sh"])


class InstallAgentsVmSnapshotsScriptTest(unittest.TestCase):
    def test_script_syntax_and_shellcheck(self) -> None:
        assert_bash_syntax_and_shellcheck(self, [INSTALL_SCRIPT])

    def test_rejects_bad_arguments_and_missing_repo_dir(self) -> None:
        self.assertEqual(_run_install("--unknown").returncode, 2)
        self.assertEqual(_run_install("--repo-dir").returncode, 2)
        self.assertEqual(_run_install("--repo-dir", "/nonexistent/path/xyz").returncode, 2)

    def test_dry_run_install_idempotency_and_legacy_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            wf_dir = repo / ".github" / "workflows"
            wf_dir.mkdir(parents=True)
            legacy = wf_dir / "active-model-snapshot.yml"
            legacy.write_text("name: legacy\n", encoding="utf-8")
            target = wf_dir / "agents-vm-snapshots.yml"

            dry = _run_install("--repo-dir", str(repo), "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertFalse(target.exists())
            self.assertTrue(legacy.exists())

            res = _run_install("--repo-dir", str(repo))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(target.read_text(encoding="utf-8"), WORKFLOW_TEMPLATE.read_text(encoding="utf-8"))
            self.assertFalse(legacy.exists())

            # Re-running is an idempotent no-op.
            res2 = _run_install("--repo-dir", str(repo))
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("up to date", res2.stderr)

    def test_keep_legacy_preserves_old_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            wf_dir = repo / ".github" / "workflows"
            wf_dir.mkdir(parents=True)
            legacy = wf_dir / "active-model-snapshot.yml"
            legacy.write_text("name: legacy\n", encoding="utf-8")

            res = _run_install("--repo-dir", str(repo), "--keep-legacy")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((wf_dir / "agents-vm-snapshots.yml").is_file())
            self.assertTrue(legacy.is_file())


if __name__ == "__main__":
    unittest.main()
