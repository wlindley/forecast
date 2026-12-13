from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from git_helpers import git_ok, init_repo_pair

INFRA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = INFRA_DIR.parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "status-page.yml"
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
        script_text = _strip_comments((REPO_ROOT / "infra" / "workflows" / "status-page.sh").read_text(encoding="utf-8"))
        wf_fragments = [
            "bash infra/workflows/status-page.sh",
            "actions/upload-pages-artifact@v3",
            "actions/deploy-pages@v4",
            "name: github-pages",
        ]
        wf_pos = {}
        for fragment in wf_fragments:
            idx = self.text.find(fragment)
            self.assertNotEqual(idx, -1, f"Missing expected workflow fragment: {fragment!r}")
            wf_pos[fragment] = idx
        self.assertLess(wf_pos["bash infra/workflows/status-page.sh"], wf_pos["actions/upload-pages-artifact@v3"])
        self.assertLess(wf_pos["actions/upload-pages-artifact@v3"], wf_pos["actions/deploy-pages@v4"])

        script_fragments = [
            "pip install -r requirements.txt",
            "npm --prefix site ci",
            "npm --prefix site run build",
            "data/*",
            "fetch_status_data",
            "python3 -m status_page build",
            "--write-history-dir",
            "--out-dir site/dist",
            "python3 -m status_page validate --out-dir site/dist",
            "push_status_data",
            "site/dist/.nojekyll",
        ]
        sc_pos = {}
        for fragment in script_fragments:
            idx = script_text.find(fragment)
            self.assertNotEqual(idx, -1, f"Missing expected script fragment: {fragment!r}")
            sc_pos[fragment] = idx
        self.assertLess(sc_pos["pip install -r requirements.txt"], sc_pos["python3 -m status_page build"])
        self.assertLess(sc_pos["python3 -m status_page build"], sc_pos["python3 -m status_page validate --out-dir site/dist"])
        self.assertLess(sc_pos["python3 -m status_page validate --out-dir site/dist"], sc_pos["push_status_data"])

    def test_full_git_history_and_python_setup_precede_workflow_script(self) -> None:
        run_idx = self.text.find("bash infra/workflows/status-page.sh")
        depth_idx = self.text.find("fetch-depth: 0")
        setup_py_idx = self.text.find("actions/setup-python@")
        self.assertNotEqual(depth_idx, -1, "Missing fetch-depth: 0 on checkout")
        self.assertNotEqual(setup_py_idx, -1, "Missing actions/setup-python step")
        self.assertLess(depth_idx, run_idx)
        self.assertLess(setup_py_idx, run_idx)


def _run_checked(case: unittest.TestCase, cmd: list[str], *, cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    case.assertEqual(res.returncode, 0, res.stderr or res.stdout)


class StatusPagePipelineIntegrationTest(unittest.TestCase):
    def test_build_validate_and_push_history_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = init_repo_pair(root, readme_text="# test\n")
            out_dir, hist_dir = root / "dist", root / "history"
            hist_dir.mkdir()
            _run_checked(
                self,
                [
                    sys.executable, "-m", "status_page", "build",
                    "--repo-dir", str(work), "--out-dir", str(out_dir),
                    "--history-dir", str(hist_dir), "--trigger", "schedule",
                    "--app-version", "deadbeef01234567",
                ],
                cwd=REPO_ROOT,
            )
            _run_checked(
                self,
                [sys.executable, "-m", "status_page", "validate", "--out-dir", str(out_dir)],
                cwd=REPO_ROOT,
            )
            _run_checked(
                self,
                [
                    "bash", str(PUSH_SCRIPT),
                    "--repo-dir", str(work), "--history-dir", str(hist_dir),
                    "--branch", "status-data", "--remote", "origin", "--retry-delay", "0",
                ],
            )
            self.assertIn('"schemaVersion":1', git_ok(bare, "show", "status-data:meta.json"))

    def test_build_with_write_history_dir_preserves_concurrent_external_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = init_repo_pair(root, readme_text="# test\n")
            read_dir, write_dir, out_dir = root / "read-history", root / "write-history", root / "dist"
            (read_dir / "snapshots" / "pipeline_health").mkdir(parents=True)
            (read_dir / "snapshots" / "code_review").mkdir(parents=True)
            (read_dir / "snapshots" / "pipeline_health" / "latest.json").write_text(
                '{"category":"pipeline","generatedAt":"2026-12-13T17:55:27Z","history":[],"payload":{},"schemaVersion":1,"sectionId":"pipeline_health","status":"ok","summary":"old","title":"Data Pipeline Health"}\n',
                encoding="utf-8",
            )
            (read_dir / "snapshots" / "code_review" / "cache.json").write_text('{"entries":{"a":1}}\n', encoding="utf-8")
            _run_checked(
                self,
                ["bash", str(PUSH_SCRIPT), "--repo-dir", str(work), "--history-dir", str(read_dir), "--retry-delay", "0"],
            )

            fresh_dir = root / "fresh-external"
            (fresh_dir / "snapshots" / "pipeline_health").mkdir(parents=True)
            (fresh_dir / "snapshots" / "code_review").mkdir(parents=True)
            (fresh_dir / "snapshots" / "pipeline_health" / "latest.json").write_text(
                '{"category":"pipeline","generatedAt":"2026-12-13T18:05:47Z","history":[],"payload":{},"schemaVersion":1,"sectionId":"pipeline_health","status":"ok","summary":"fresh","title":"Data Pipeline Health"}\n',
                encoding="utf-8",
            )
            (fresh_dir / "snapshots" / "code_review" / "cache.json").write_text('{"entries":{"a":1,"b":2}}\n', encoding="utf-8")
            _run_checked(
                self,
                ["bash", str(PUSH_SCRIPT), "--repo-dir", str(work), "--history-dir", str(fresh_dir), "--retry-delay", "0"],
            )

            write_dir.mkdir()
            _run_checked(
                self,
                [
                    sys.executable, "-m", "status_page", "build",
                    "--repo-dir", str(work), "--out-dir", str(out_dir),
                    "--history-dir", str(read_dir), "--write-history-dir", str(write_dir),
                    "--trigger", "push", "--app-version", "deadbeef01234567",
                ],
                cwd=REPO_ROOT,
            )
            _run_checked(
                self,
                ["bash", str(PUSH_SCRIPT), "--repo-dir", str(work), "--history-dir", str(write_dir), "--retry-delay", "0"],
            )

            ph = json.loads(git_ok(bare, "show", "status-data:snapshots/pipeline_health/latest.json"))
            self.assertEqual(ph["summary"], "fresh")
            self.assertEqual(ph["generatedAt"], "2026-12-13T18:05:47Z")
            cache = json.loads(git_ok(bare, "show", "status-data:snapshots/code_review/cache.json"))
            self.assertEqual(cache, {"entries": {"a": 1, "b": 2}})
            ov = json.loads(git_ok(bare, "show", "status-data:snapshots/overview/latest.json"))
            self.assertEqual(ov["sectionId"], "overview")


if __name__ == "__main__":
    unittest.main()
