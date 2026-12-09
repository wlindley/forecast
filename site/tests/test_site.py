"""CI and local verification gate for the `site/` TypeScript/React/Vite SPA.

User docs:
    Runs automatically as part of `python3 tools/run_tests.py` (and in GitHub
    Actions `unit-tests` with zero workflow edits) or directly via:
        python3 tools/run_tests.py site/tests

Maintainer docs:
    Resolves Node >= 20 (or downloads verified Node 22 LTS into user cache),
    syncs `site/node_modules` from `package-lock.json` via a SHA-256 stamp,
    generates a live `status_page` bundle into a temp directory, and runs
    `tsc --noEmit`, `vitest run` (including the live Python->TS contract test),
    and `vite build` with base-path safety assertions.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SITE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _SITE_DIR.parent
_SCRIPTS_DIR = _SITE_DIR / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from node_toolchain import NodeToolchain, ensure_node_toolchain  # noqa: E402

_LOCK_STAMP = _SITE_DIR / "node_modules" / ".forecast-lock-sha256"


def _lockfile_sha256() -> str:
    return hashlib.sha256((_SITE_DIR / "package-lock.json").read_bytes()).hexdigest()


def _run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        output = (proc.stdout + proc.stderr).strip()
        raise AssertionError(f"{label} failed (exit {proc.returncode}):\n{output}")
    return proc


def _ensure_node_modules(tc: NodeToolchain) -> None:
    expected = _lockfile_sha256()
    if _LOCK_STAMP.is_file() and _LOCK_STAMP.read_text(encoding="utf-8").strip() == expected:
        return
    _run_checked(
        [str(tc.npm_bin), "--prefix", str(_SITE_DIR), "ci", "--no-audit", "--no-fund"],
        cwd=_REPO_ROOT,
        env=dict(tc.env),
        label="npm ci",
    )
    _LOCK_STAMP.write_text(expected + "\n", encoding="utf-8")


class SiteBuildAndTestSuite(unittest.TestCase):
    _toolchain: NodeToolchain

    @classmethod
    def setUpClass(cls) -> None:
        cls._toolchain = ensure_node_toolchain()
        _ensure_node_modules(cls._toolchain)

    def test_typecheck_vitest_and_python_ts_contract(self) -> None:
        env = dict(self._toolchain.env)
        npm = str(self._toolchain.npm_bin)
        _run_checked([npm, "--prefix", str(_SITE_DIR), "run", "typecheck"], cwd=_REPO_ROOT, env=env, label="tsc")
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            history_dir = Path(tmp) / "history"
            # Why set recursion guard: prevents status_page build -> run_tests -> site/tests loop.
            build_env = {**env, "STATUS_PAGE_SKIP_CODE_QUALITY_TESTS": "1"}
            _run_checked(
                [
                    sys.executable, "-m", "status_page", "build",
                    "--repo-dir", str(_REPO_ROOT),
                    "--history-dir", str(history_dir),
                    "--out-dir", str(bundle_dir),
                    "--trigger", "ci_contract_test",
                    "--no-write-history",
                ],
                cwd=_REPO_ROOT,
                env=build_env,
                label="status_page build",
            )
            env["STATUS_PAGE_CONTRACT_DIR"] = str(bundle_dir)
            _run_checked([npm, "--prefix", str(_SITE_DIR), "test"], cwd=_REPO_ROOT, env=env, label="vitest")

    def test_vite_production_build_uses_relative_asset_paths(self) -> None:
        env = dict(self._toolchain.env)
        npm = str(self._toolchain.npm_bin)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dist"
            _run_checked(
                [npm, "--prefix", str(_SITE_DIR), "run", "build", "--", "--outDir", str(out_dir)],
                cwd=_REPO_ROOT,
                env=env,
                label="vite build",
            )
            index_html = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("./assets/", index_html)
            self.assertNotIn('"/assets/', index_html)


if __name__ == "__main__":
    unittest.main()
