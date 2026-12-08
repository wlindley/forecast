"""Boundary tests for infra/status-page/enable-pages.sh using fake `gh` and local git."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parents[1]
ENABLE_SCRIPT = INFRA_DIR / "enable-pages.sh"


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Owner", "GIT_AUTHOR_EMAIL": "owner@example.com",
        "GIT_COMMITTER_NAME": "Owner", "GIT_COMMITTER_EMAIL": "owner@example.com",
    }
    res = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(f"git {args} failed: {res.stderr or res.stdout}")
    return res.stdout.strip()


def _init_repo_with_template(root: Path, template_body: str = "name: status-page\n") -> tuple[Path, Path]:
    bare, work = root / "origin.git", root / "work"
    bare.mkdir()
    _git(bare, "init", "--bare", "--initial-branch=main")
    _git(root, "clone", str(bare), str(work))
    _git(work, "checkout", "-B", "main")
    tpl = work / "infra" / "status-page" / "status-page.yml"
    tpl.parent.mkdir(parents=True, exist_ok=True)
    tpl.write_text(template_body, encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-m", "Add status-page template")
    _git(work, "push", "-u", "origin", "main")
    return bare, work


def _install_fake_gh(bin_dir: Path, log_file: Path, state_file: Path, *, fail_code: str = "") -> None:
    """Create a hand-written fake `gh` CLI executable on PATH (no mocking libs)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    gh_bin = bin_dir / "gh"
    gh_bin.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f'printf "%s\\n" "$*" >> "{log_file}"\n'
        'if [[ "${1:-}" == "auth" && "${2:-}" == "status" ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "api" ]]; then\n'
        '  shift\n'
        '  method="GET"\n'
        '  if [[ "${1:-}" == "--method" ]]; then method="$2"; shift 2; fi\n'
        f'  if [[ -n "{fail_code}" ]]; then echo "gh: HTTP {fail_code} Forbidden" >&2; exit 1; fi\n'
        f'  if [[ "${{method}}" == "GET" ]]; then\n'
        f'    if [[ ! -f "{state_file}" ]]; then echo "gh: Not Found (HTTP 404)" >&2; exit 1; fi\n'
        f'    cat "{state_file}"\n'
        '    exit 0\n'
        '  fi\n'
        f'  printf "workflow\\n" > "{state_file}"\n'
        '  exit 0\n'
        'fi\n'
        'exit 1\n',
        encoding="utf-8",
    )
    gh_bin.chmod(gh_bin.stat().st_mode | stat.S_IXUSR)


def _run_enable(bin_dir: Path | None, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Owner", "GIT_AUTHOR_EMAIL": "owner@example.com",
        "GIT_COMMITTER_NAME": "Owner", "GIT_COMMITTER_EMAIL": "owner@example.com",
    }
    if bin_dir is not None:
        env["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    return subprocess.run(["bash", str(ENABLE_SCRIPT), *args], env=env, capture_output=True, text=True, check=False)


class EnablePagesStaticAndArgsTest(unittest.TestCase):
    def test_script_parses_and_passes_shellcheck(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(ENABLE_SCRIPT)], check=False).returncode, 0)
        if shutil.which("shellcheck"):
            res = subprocess.run(
                ["shellcheck", "-x", ENABLE_SCRIPT.name], cwd=INFRA_DIR, capture_output=True, text=True, check=False
            )
            self.assertEqual(res.returncode, 0, res.stdout)

    def test_rejects_bad_arguments_and_invalid_repo_slug(self) -> None:
        self.assertEqual(_run_enable(None, "--unknown").returncode, 2)
        self.assertEqual(_run_enable(None, "--repo", "not-a-slug").returncode, 2)


class EnablePagesBehaviorTest(unittest.TestCase):
    def test_enables_pages_installs_workflow_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_with_template(root, "name: status-page\n# body\n")
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            _install_fake_gh(bin_dir, gh_log, gh_state)

            res = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--method POST repos/wlindley/forecast/pages -f build_type=workflow" in c for c in calls))
            self.assertEqual(_git(bare, "show", "main:.github/workflows/status-page.yml"), "name: status-page\n# body")

            # Re-running when already enabled and up to date makes zero POST/PUT calls and zero commits.
            head_sha = _git(bare, "rev-parse", "main")
            gh_log.write_text("", encoding="utf-8")
            res2 = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res2.returncode, 0, res2.stderr)
            calls2 = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any("--method POST" in c or "--method PUT" in c for c in calls2))
            self.assertEqual(_git(bare, "rev-parse", "main"), head_sha)

    def test_switches_legacy_pages_to_workflow_via_put(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _bare, work = _init_repo_with_template(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            gh_state.write_text("legacy\n", encoding="utf-8")
            _install_fake_gh(bin_dir, gh_log, gh_state)

            res = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--method PUT repos/wlindley/forecast/pages -f build_type=workflow" in c for c in calls))

    def test_dry_run_makes_no_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_with_template(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            _install_fake_gh(bin_dir, gh_log, gh_state)
            head_sha = _git(bare, "rev-parse", "main")

            res = _run_enable(bin_dir, "--repo-dir", str(work), "--dry-run")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((work / ".github" / "workflows" / "status-page.yml").exists())
            self.assertEqual(_git(bare, "rev-parse", "main"), head_sha)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any("--method POST" in c or "--method PUT" in c for c in calls))

    def test_rejects_dirty_tree_wrong_branch_and_non_404_api_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _bare, work = _init_repo_with_template(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            _install_fake_gh(bin_dir, gh_log, gh_state)

            # Dirty working tree rejected.
            (work / "dirty.txt").write_text("x\n", encoding="utf-8")
            dirty = _run_enable(bin_dir, "--repo-dir", str(work))
            self.assertEqual(dirty.returncode, 1)
            self.assertIn("working tree must be clean", dirty.stderr)
            (work / "dirty.txt").unlink()

            # Wrong branch rejected.
            _git(work, "checkout", "-b", "feature")
            wrong = _run_enable(bin_dir, "--repo-dir", str(work))
            self.assertEqual(wrong.returncode, 1)
            self.assertIn("must be on branch 'main'", wrong.stderr)
            _git(work, "checkout", "main")

            # Non-404 API error (e.g. 403) surfaces cleanly without mutating git.
            _install_fake_gh(bin_dir, gh_log, gh_state, fail_code="403")
            err = _run_enable(bin_dir, "--repo-dir", str(work))
            self.assertEqual(err.returncode, 1)
            self.assertIn("403", err.stderr)
            self.assertFalse((work / ".github" / "workflows" / "status-page.yml").exists())


if __name__ == "__main__":
    unittest.main()
