"""Contract, lint, and behavior tests for thin workflows and `infra/workflows/*.sh`."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from forecast_common.testing import assert_bash_syntax_and_shellcheck

WORKFLOW_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKFLOW_SCRIPTS_DIR.parents[1]
GITHUB_WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
LIB_SH = WORKFLOW_SCRIPTS_DIR / "lib.sh"
STATUS_PAGE_SH = WORKFLOW_SCRIPTS_DIR / "status-page.sh"
BACKTEST_SH = WORKFLOW_SCRIPTS_DIR / "backtest.sh"

_THIN_RUN_RE = re.compile(r"^bash infra/workflows/([a-z0-9_-]+\.sh)(?: [a-z0-9_-]+)?$")


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}")
    return proc.stdout


def _source_run(script: Path, cmd: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = {**os.environ, **(env or {})}
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'source "{script}" && {cmd}'],
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )


def _init_repo_with_status_branch(root: Path, files: dict[str, str] | None) -> Path:
    bare = root / "remote.git"
    work = root / "work"
    bare.mkdir()
    _git(bare, "init", "--bare")
    _git(root, "clone", str(bare), str(work))
    _git(work, "config", "user.name", "test")
    _git(work, "config", "user.email", "test@example.com")
    (work / "README.md").write_text("# test\n", encoding="utf-8")
    _git(work, "add", "README.md")
    _git(work, "commit", "-m", "init")
    _git(work, "push", "origin", "HEAD:refs/heads/main")
    if files is not None:
        _git(work, "checkout", "--orphan", "status-data")
        _git(work, "rm", "-rf", ".")
        for rel, content in files.items():
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        _git(work, "add", "-A")
        _git(work, "commit", "-m", "seed status-data")
        _git(work, "push", "origin", "HEAD:refs/heads/status-data")
        _git(work, "checkout", "main")
        _git(work, "branch", "-D", "status-data")
    return work


class WorkflowScriptLintTest(unittest.TestCase):
    def test_all_workflow_scripts_pass_bash_n_and_shellcheck(self) -> None:
        scripts = sorted(WORKFLOW_SCRIPTS_DIR.glob("*.sh"))
        self.assertGreaterEqual(len(scripts), 10)
        assert_bash_syntax_and_shellcheck(self, scripts, script_dir=WORKFLOW_SCRIPTS_DIR)


class ThinWorkflowContractTest(unittest.TestCase):
    def test_every_workflow_run_step_delegates_to_single_checked_in_script(self) -> None:
        workflows = sorted(GITHUB_WORKFLOWS_DIR.glob("*.yml"))
        self.assertGreater(len(workflows), 0)
        for wf_path in workflows:
            parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, f"{wf_path.name} must parse to a YAML mapping")
            for job_id, job in (parsed.get("jobs") or {}).items():
                for idx, step in enumerate(job.get("steps") or []):
                    run_cmd = step.get("run")
                    if run_cmd is None:
                        continue
                    stripped = str(run_cmd).strip()
                    self.assertNotIn("\n", stripped, f"{wf_path.name}:{job_id}[{idx}] must not inline multiline shell")
                    match = _THIN_RUN_RE.match(stripped)
                    self.assertIsNotNone(
                        match,
                        f"{wf_path.name}:{job_id}[{idx}] run step must call `bash infra/workflows/<name>.sh [subcmd]`, got {stripped!r}",
                    )
                    assert match is not None
                    script_path = WORKFLOW_SCRIPTS_DIR / match.group(1)
                    self.assertTrue(script_path.is_file(), f"Missing workflow script {script_path}")
                    self.assertTrue(os.access(script_path, os.X_OK), f"Workflow script must be executable: {script_path}")


class WorkflowLibTest(unittest.TestCase):
    def test_add_local_bin_to_path_prepends_home_local_bin(self) -> None:
        res = _source_run(LIB_SH, 'add_local_bin_to_path && printf "%s" "$PATH"', env={"HOME": "/tmp/fakehome"})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(res.stdout.startswith("/tmp/fakehome/.local/bin:"))

    def test_fetch_status_data_handles_missing_and_existing_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files=None)
            dest = root / "out-empty"
            res = _source_run(LIB_SH, f'fetch_status_data "{dest}" "{work}"')
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(dest.is_dir())
            self.assertEqual(list(dest.iterdir()), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files={"snapshots/models/latest.json": '{"ok":true}\n'})
            dest = root / "out-seeded"
            res = _source_run(LIB_SH, f'fetch_status_data "{dest}" "{work}"')
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((dest / "snapshots" / "models" / "latest.json").read_text(encoding="utf-8"), '{"ok":true}\n')

    def test_fetch_status_data_file_extracts_existing_and_omits_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files={"snapshots/models/latest.json": '{"v":1}\n'})
            hit = root / "hit.json"
            miss = root / "miss.json"
            res_hit = _source_run(LIB_SH, f'fetch_status_data_file "snapshots/models/latest.json" "{hit}" "{work}"')
            self.assertEqual(res_hit.returncode, 0, res_hit.stderr)
            self.assertEqual(hit.read_text(encoding="utf-8"), '{"v":1}\n')
            res_miss = _source_run(LIB_SH, f'fetch_status_data_file "snapshots/missing.json" "{miss}" "{work}"')
            self.assertEqual(res_miss.returncode, 0, res_miss.stderr)
            self.assertFalse(miss.exists())


class WorkflowScriptsBehaviorTest(unittest.TestCase):
    def test_status_page_compute_app_version_ignores_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp) / "dist"
            (dist / "data").mkdir(parents=True)
            (dist / "index.html").write_text("<html>v1</html>", encoding="utf-8")
            (dist / "data" / "meta.json").write_text('{"n":1}', encoding="utf-8")
            v1 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertEqual(v1.returncode, 0, v1.stderr)
            self.assertEqual(len(v1.stdout.strip()), 16)

            (dist / "data" / "meta.json").write_text('{"n":2}', encoding="utf-8")
            v2 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertEqual(v1.stdout.strip(), v2.stdout.strip())

            (dist / "index.html").write_text("<html>v2</html>", encoding="utf-8")
            v3 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertNotEqual(v1.stdout.strip(), v3.stdout.strip())

    def test_backtest_resolve_push_diff_range_and_usage(self) -> None:
        zero = "0" * 40
        r_default = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": "", "GITHUB_SHA": "abc"})
        self.assertEqual(r_default.stdout.strip(), "HEAD~1..HEAD")
        r_zero = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": zero, "GITHUB_SHA": "abc"})
        self.assertEqual(r_zero.stdout.strip(), "HEAD~1..HEAD")
        r_range = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": "111", "GITHUB_SHA": "222"})
        self.assertEqual(r_range.stdout.strip(), "111..222")

        bad = subprocess.run(["bash", str(BACKTEST_SH), "unknown"], capture_output=True, text=True, check=False)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("usage: backtest.sh <run|publish>", bad.stderr)


if __name__ == "__main__":
    unittest.main()
