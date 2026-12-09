"""Boundary tests for infra/status-page/push_history.sh using real local git repos."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parents[1]
PUSH_SCRIPT = INFRA_DIR / "push_history.sh"


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Author", "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Author", "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _git_ok(cwd: Path, *args: str) -> str:
    res = _git(cwd, *args)
    if res.returncode != 0:
        raise AssertionError(f"git {args} failed: {res.stderr or res.stdout}")
    return res.stdout.strip()


def _init_repo_pair(root: Path) -> tuple[Path, Path]:
    """Create a bare origin remote and a working clone with an initial main commit."""
    bare = root / "origin.git"
    work = root / "work"
    bare.mkdir()
    _git_ok(bare, "init", "--bare", "--initial-branch=main")
    _git_ok(root, "clone", str(bare), str(work))
    _git_ok(work, "checkout", "-B", "main")
    (work / "README.md").write_text("# forecast\n", encoding="utf-8")
    _git_ok(work, "add", "README.md")
    _git_ok(work, "commit", "-m", "Initial commit")
    _git_ok(work, "push", "-u", "origin", "main")
    return bare, work


def _write_history(history_dir: Path, points: Sequence[Mapping[str, object]], updated_at: str) -> None:
    snap_dir = history_dir / "snapshots" / "overview"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / "meta.json").write_text(
        json.dumps({"schemaVersion": 1, "updatedAt": updated_at}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (snap_dir / "latest.json").write_text(
        json.dumps({"sectionId": "overview", "generatedAt": updated_at}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [json.dumps(p, sort_keys=True, separators=(",", ":")) for p in points]
    (snap_dir / "history.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_push(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(PUSH_SCRIPT), *args], capture_output=True, text=True, check=False)


def _install_race_hook(bare: Path, concurrent: Path, marker: Path) -> None:
    hook = bare / "hooks" / "pre-receive"
    hook.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f'if [[ ! -f "{marker}" ]]; then\n'
        f'  touch "{marker}"\n'
        "  env -u GIT_DIR -u GIT_WORK_TREE -u GIT_QUARANTINE_PATH "
        "-u GIT_OBJECT_DIRECTORY -u GIT_ALTERNATE_OBJECT_DIRECTORIES "
        f'git -C "{concurrent}" push origin status-data >/dev/null\n'
        '  echo "simulated concurrent race" >&2\n  exit 1\nfi\n',
        encoding="utf-8",
    )
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)


def _prepare_concurrent_commit(root: Path, bare: Path, point: Mapping[str, object]) -> Path:
    concurrent = root / "concurrent"
    _git_ok(root, "clone", "--branch", "status-data", str(bare), str(concurrent))
    (concurrent / "snapshots" / "active_model").mkdir(parents=True, exist_ok=True)
    (concurrent / "snapshots" / "active_model" / "latest.json").write_text(
        '{"sectionId":"active_model"}\n', encoding="utf-8"
    )
    with (concurrent / "snapshots" / "overview" / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(point, sort_keys=True, separators=(",", ":")) + "\n")
    _git_ok(concurrent, "add", "-A")
    _git_ok(concurrent, "commit", "-m", "Concurrent agents-vm + overview update")
    return concurrent


class PushHistoryStaticAndArgsTest(unittest.TestCase):
    def test_script_parses_and_passes_shellcheck(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(PUSH_SCRIPT)], check=False).returncode, 0)
        if shutil.which("shellcheck"):
            res = subprocess.run(
                ["shellcheck", "-x", PUSH_SCRIPT.name], cwd=INFRA_DIR, capture_output=True, text=True, check=False
            )
            self.assertEqual(res.returncode, 0, res.stdout)

    def test_rejects_missing_or_invalid_arguments(self) -> None:
        self.assertEqual(_run_push().returncode, 2)
        self.assertEqual(_run_push("--bogus").returncode, 2)
        self.assertEqual(_run_push("--history-dir", "/nonexistent/path/xyz").returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_run_push("--history-dir", tmp, "--max-retries", "0").returncode, 2)


class PushHistoryBehaviorTest(unittest.TestCase):
    def test_bootstraps_orphan_branch_and_is_idempotent_on_repeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_pair(root)
            hist = root / "history"
            p1 = {"pointId": "p1", "timestamp": "2026-12-08T01:00:00Z", "metrics": {"n": 1}}
            _write_history(hist, [p1], "2026-12-08T01:00:00Z")

            res = _run_push("--repo-dir", str(work), "--history-dir", str(hist), "--retry-delay", "0")
            self.assertEqual(res.returncode, 0, res.stderr)

            # Verify orphan branch has zero shared ancestry with main and exact content.
            self.assertNotEqual(_git(bare, "merge-base", "main", "status-data").returncode, 0)
            parents = _git_ok(bare, "rev-list", "--parents", "-n", "1", "status-data").split()
            self.assertEqual(len(parents), 1)
            meta = json.loads(_git_ok(bare, "show", "status-data:meta.json"))
            self.assertEqual(meta["updatedAt"], "2026-12-08T01:00:00Z")

            # Verify working clone stays clean on main with no leftover worktrees.
            self.assertEqual(_git_ok(work, "rev-parse", "--abbrev-ref", "HEAD"), "main")
            self.assertEqual(_git_ok(work, "status", "--porcelain"), "")
            self.assertEqual(len(_git_ok(work, "worktree", "list", "--porcelain").split("worktree ")) - 1, 1)

            # Re-running with identical history is a clean no-op (same commit SHA).
            first_sha = _git_ok(bare, "rev-parse", "status-data")
            res2 = _run_push("--repo-dir", str(work), "--history-dir", str(hist), "--retry-delay", "0")
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertEqual(_git_ok(bare, "rev-parse", "status-data"), first_sha)

    def test_retries_push_race_merging_jsonl_and_preserving_sibling_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_pair(root)
            hist = root / "history"
            p1 = {"pointId": "p1", "timestamp": "2026-12-08T01:00:00Z", "metrics": {"n": 1}}
            p2 = {"pointId": "p2", "timestamp": "2026-12-08T02:00:00Z", "metrics": {"n": 2}}
            p3 = {"pointId": "p3", "timestamp": "2026-12-08T03:00:00Z", "metrics": {"n": 3}}
            _write_history(hist, [p1], "2026-12-08T01:00:00Z")
            self.assertEqual(_run_push("--repo-dir", str(work), "--history-dir", str(hist), "--retry-delay", "0").returncode, 0)

            concurrent = _prepare_concurrent_commit(root, bare, p2)
            _install_race_hook(bare, concurrent, root / "race_triggered")

            _write_history(hist, [p1, p3], "2026-12-08T03:00:00Z")
            res = _run_push("--repo-dir", str(work), "--history-dir", str(hist), "--max-retries", "3", "--retry-delay", "0")
            self.assertEqual(res.returncode, 0, res.stderr)

            lines = _git_ok(bare, "show", "status-data:snapshots/overview/history.jsonl").splitlines()
            ids = [json.loads(line)["pointId"] for line in lines]
            self.assertEqual(ids, ["p1", "p2", "p3"])
            sibling = json.loads(_git_ok(bare, "show", "status-data:snapshots/active_model/latest.json"))
            self.assertEqual(sibling["sectionId"], "active_model")

    def test_fails_cleanly_when_retries_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_pair(root)
            hist = root / "history"
            _write_history(hist, [{"pointId": "p1", "timestamp": "2026-12-08T01:00:00Z", "metrics": {}}], "2026-12-08T01:00:00Z")
            hook = bare / "hooks" / "pre-receive"
            hook.write_text("#!/usr/bin/env bash\necho rejected >&2\nexit 1\n", encoding="utf-8")
            hook.chmod(hook.stat().st_mode | stat.S_IXUSR)

            res = _run_push("--repo-dir", str(work), "--history-dir", str(hist), "--max-retries", "2", "--retry-delay", "0")
            self.assertEqual(res.returncode, 1)
            self.assertIn("failed after 2 attempt", res.stderr)
            self.assertEqual(len(_git_ok(work, "worktree", "list", "--porcelain").split("worktree ")) - 1, 1)


if __name__ == "__main__":
    unittest.main()
