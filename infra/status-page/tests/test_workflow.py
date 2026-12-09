"""Contract and security-invariant tests for infra/status-page/status-page.yml."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = INFRA_DIR.parents[1]
WORKFLOW_PATH = INFRA_DIR / "status-page.yml"
PUSH_SCRIPT = INFRA_DIR / "push_history.sh"


def _strip_comments(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


class StatusPageWorkflowContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.text = _strip_comments(self.raw)

    def test_valid_yaml_when_pyyaml_available(self) -> None:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            self.skipTest("PyYAML not installed")
        parsed = yaml.safe_load(self.raw)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["name"], "status-page")
        self.assertIn("build", parsed["jobs"])
        self.assertIn("deploy", parsed["jobs"])

    def test_triggers_and_no_pull_request_events(self) -> None:
        # Security invariant: workflow writes `status-data` and deploys GitHub Pages.
        self.assertIsNone(re.search(r"\bpull_request(_target)?\b", self.text))
        self.assertIn("branches: [main]", self.text)
        self.assertRegex(self.text, r'cron:\s*["\']0 11 \* \* \*["\']')
        self.assertIn("workflow_dispatch:", self.text)

    def test_concurrency_and_least_privilege_permissions(self) -> None:
        self.assertIn("group: status-page-deploy", self.text)
        self.assertIn("cancel-in-progress: false", self.text)
        self.assertIn("contents: write", self.text)
        self.assertIn("pages: write", self.text)
        self.assertIn("id-token: write", self.text)
        self.assertNotIn("self-hosted", self.text)
        self.assertGreaterEqual(self.text.count("runs-on: ubuntu-latest"), 2)
        self.assertGreaterEqual(self.text.count("timeout-minutes:"), 2)

    def test_build_validate_history_push_and_pages_deploy_order(self) -> None:
        required_fragments = [
            "fetch-depth: 0",
            "pip install -r requirements.txt",
            "npm --prefix site ci",
            "npm --prefix site run build",
            "site/dist/data/*",
            "python3 -m status_page build",
            "--out-dir site/dist",
            "python3 -m status_page validate --out-dir site/dist",
            "bash infra/status-page/push_history.sh",
            "--branch status-data",
            "site/dist/.nojekyll",
            "actions/upload-pages-artifact@v3",
            "actions/deploy-pages@v4",
            "name: github-pages",
        ]
        positions = []
        for fragment in required_fragments:
            idx = self.text.find(fragment)
            self.assertNotEqual(idx, -1, f"Missing expected workflow fragment: {fragment!r}")
            positions.append((fragment, idx))
        # Verify dependencies install before build, and validate runs before push/deploy.
        pos = dict(positions)
        self.assertLess(pos["fetch-depth: 0"], pos["python3 -m status_page build"])
        self.assertLess(pos["pip install -r requirements.txt"], pos["python3 -m status_page build"])
        self.assertLess(pos["python3 -m status_page build"], pos["python3 -m status_page validate --out-dir site/dist"])
        self.assertLess(pos["python3 -m status_page validate --out-dir site/dist"], pos["bash infra/status-page/push_history.sh"])
        self.assertLess(pos["bash infra/status-page/push_history.sh"], pos["actions/upload-pages-artifact@v3"])
        self.assertLess(pos["actions/upload-pages-artifact@v3"], pos["actions/deploy-pages@v4"])


class StatusPagePipelineIntegrationTest(unittest.TestCase):
    def test_build_validate_and_push_history_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = root / "origin.git", root / "work"
            bare.mkdir()
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "CI", "GIT_AUTHOR_EMAIL": "ci@example.com",
                "GIT_COMMITTER_NAME": "CI", "GIT_COMMITTER_EMAIL": "ci@example.com",
            }
            for cwd, args in [
                (bare, ["init", "--bare", "--initial-branch=main"]),
                (root, ["clone", str(bare), str(work)]),
                (work, ["checkout", "-B", "main"]),
            ]:
                self.assertEqual(
                    subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, check=False).returncode, 0
                )
            (work / "README.md").write_text("# test\n", encoding="utf-8")
            for args in [["add", "README.md"], ["commit", "-m", "init"], ["push", "-u", "origin", "main"]]:
                self.assertEqual(
                    subprocess.run(["git", *args], cwd=work, env=env, capture_output=True, check=False).returncode, 0
                )

            out_dir, hist_dir = root / "dist", root / "history"
            hist_dir.mkdir()
            build = subprocess.run(
                [
                    sys.executable, "-m", "status_page", "build",
                    "--repo-dir", str(work), "--out-dir", str(out_dir),
                    "--history-dir", str(hist_dir), "--trigger", "schedule",
                    "--app-version", "deadbeef01234567",
                ],
                cwd=REPO_ROOT, capture_output=True, text=True, check=False,
            )
            self.assertEqual(build.returncode, 0, build.stderr)

            validate = subprocess.run(
                [sys.executable, "-m", "status_page", "validate", "--out-dir", str(out_dir)],
                cwd=REPO_ROOT, capture_output=True, text=True, check=False,
            )
            self.assertEqual(validate.returncode, 0, validate.stderr)

            push = subprocess.run(
                [
                    "bash", str(PUSH_SCRIPT),
                    "--repo-dir", str(work), "--history-dir", str(hist_dir),
                    "--branch", "status-data", "--remote", "origin", "--retry-delay", "0",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(push.returncode, 0, push.stderr)
            meta = subprocess.run(
                ["git", "show", "status-data:meta.json"], cwd=bare, capture_output=True, text=True, check=False
            )
            self.assertEqual(meta.returncode, 0, meta.stderr)
            self.assertIn('"schemaVersion":1', meta.stdout)


if __name__ == "__main__":
    unittest.main()
