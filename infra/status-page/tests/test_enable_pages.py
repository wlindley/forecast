"""Boundary tests for infra/status-page/enable-pages.sh using a fake `gh` CLI."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

INFRA_DIR = Path(__file__).resolve().parents[1]
ENABLE_SCRIPT = INFRA_DIR / "enable-pages.sh"


def _init_repo_with_workflow(root: Path, body: str = "name: status-page\n") -> Path:
    work = root / "work"
    wf = work / ".github" / "workflows" / "status-page.yml"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text(body, encoding="utf-8")
    return work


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
    env = dict(os.environ)
    if bin_dir is not None:
        env["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    return subprocess.run(["bash", str(ENABLE_SCRIPT), *args], env=env, capture_output=True, text=True, check=False)


class EnablePagesStaticAndArgsTest(unittest.TestCase):
    def test_script_parses_and_passes_shellcheck(self) -> None:
        assert_bash_syntax_and_shellcheck(self, [ENABLE_SCRIPT])

    def test_rejects_bad_arguments_invalid_slug_and_missing_workflow(self) -> None:
        self.assertEqual(_run_enable(None, "--unknown").returncode, 2)
        self.assertEqual(_run_enable(None, "--repo", "not-a-slug").returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            missing = _run_enable(None, "--repo-dir", tmp)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("workflow missing", missing.stderr)


class EnablePagesBehaviorTest(unittest.TestCase):
    def test_enables_pages_and_is_idempotent_on_repeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_workflow(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            _install_fake_gh(bin_dir, gh_log, gh_state)

            res = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--method POST repos/wlindley/forecast/pages -f build_type=workflow" in c for c in calls))

            gh_log.write_text("", encoding="utf-8")
            res2 = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res2.returncode, 0, res2.stderr)
            calls2 = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any("--method POST" in c or "--method PUT" in c for c in calls2))

    def test_switches_legacy_pages_to_workflow_via_put(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_workflow(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            gh_state.write_text("legacy\n", encoding="utf-8")
            _install_fake_gh(bin_dir, gh_log, gh_state)

            res = _run_enable(bin_dir, "--repo-dir", str(work), "--repo", "wlindley/forecast")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--method PUT repos/wlindley/forecast/pages -f build_type=workflow" in c for c in calls))

    def test_dry_run_and_non_404_api_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_workflow(root)
            bin_dir, gh_log, gh_state = root / "bin", root / "gh.log", root / "pages.state"
            _install_fake_gh(bin_dir, gh_log, gh_state)

            dry = _run_enable(bin_dir, "--repo-dir", str(work), "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr)
            calls = gh_log.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any("--method POST" in c or "--method PUT" in c for c in calls))

            _install_fake_gh(bin_dir, gh_log, gh_state, fail_code="403")
            err = _run_enable(bin_dir, "--repo-dir", str(work))
            self.assertEqual(err.returncode, 1)
            self.assertIn("403", err.stderr)


if __name__ == "__main__":
    unittest.main()
