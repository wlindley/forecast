from __future__ import annotations

import json
import stat
import subprocess
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck
from git_helpers import git_ok as _git_ok
from git_helpers import init_repo_pair as _init_repo_pair
from git_helpers import run_git as _git

INFRA_DIR = Path(__file__).resolve().parents[1]
PUSH_SCRIPT = INFRA_DIR / "push_history.sh"


def _write_section(
    history_dir: Path,
    section_id: str,
    points: Sequence[Mapping[str, object]],
    generated_at: str,
    summary: str = "ok",
) -> None:
    snap_dir = history_dir / "snapshots" / section_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "latest.json").write_text(
        json.dumps(
            {"sectionId": section_id, "generatedAt": generated_at, "summary": summary},
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    lines = [json.dumps(p, sort_keys=True, separators=(",", ":")) for p in points]
    (snap_dir / "history.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_history(history_dir: Path, points: Sequence[Mapping[str, object]], updated_at: str) -> None:
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / "meta.json").write_text(
        json.dumps({"schemaVersion": 1, "updatedAt": updated_at}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_section(history_dir, "overview", points, updated_at)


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
        assert_bash_syntax_and_shellcheck(self, [PUSH_SCRIPT])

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

            self.assertNotEqual(_git(bare, "merge-base", "main", "status-data").returncode, 0)
            parents = _git_ok(bare, "rev-list", "--parents", "-n", "1", "status-data").split()
            self.assertEqual(len(parents), 1)
            meta = json.loads(_git_ok(bare, "show", "status-data:meta.json"))
            self.assertEqual(meta["updatedAt"], "2026-12-08T01:00:00Z")

            self.assertEqual(_git_ok(work, "rev-parse", "--abbrev-ref", "HEAD"), "main")
            self.assertEqual(_git_ok(work, "status", "--porcelain"), "")
            self.assertEqual(len(_git_ok(work, "worktree", "list", "--porcelain").split("worktree ")) - 1, 1)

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

    def test_push_race_does_not_regress_newer_external_snapshot_or_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_pair(root)
            hist = root / "history"
            ov1 = {"pointId": "ov1", "timestamp": "2026-12-13T17:55:00Z", "metrics": {"n": 1}}
            ov2 = {"pointId": "ov2", "timestamp": "2026-12-13T18:05:50Z", "metrics": {"n": 2}}
            ph1 = {"pointId": "ph1", "timestamp": "2026-12-13T17:55:27Z", "metrics": {"ok": 1}}
            ph2 = {"pointId": "ph2", "timestamp": "2026-12-13T18:05:47Z", "metrics": {"ok": 1}}
            _write_history(hist, [ov1], "2026-12-13T17:55:27Z")
            _write_section(hist, "pipeline_health", [ph1], "2026-12-13T17:55:27Z", summary="initial")
            self.assertEqual(_run_push("--repo-dir", str(work), "--history-dir", str(hist), "--retry-delay", "0").returncode, 0)

            concurrent = root / "concurrent"
            _git_ok(root, "clone", "--branch", "status-data", str(bare), str(concurrent))
            _write_section(concurrent, "pipeline_health", [ph1, ph2], "2026-12-13T18:05:47Z", summary="fresh")
            (concurrent / "meta.json").write_text(
                json.dumps({"schemaVersion": 1, "updatedAt": "2026-12-13T18:06:00Z"}, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _git_ok(concurrent, "add", "-A")
            _git_ok(concurrent, "commit", "-m", "Fresh agents-vm pipeline_health snapshot")
            _install_race_hook(bare, concurrent, root / "race_triggered")

            _write_history(hist, [ov1, ov2], "2026-12-13T18:05:50Z")
            res = _run_push("--repo-dir", str(work), "--history-dir", str(hist), "--max-retries", "3", "--retry-delay", "0")
            self.assertEqual(res.returncode, 0, res.stderr)

            ph_latest = json.loads(_git_ok(bare, "show", "status-data:snapshots/pipeline_health/latest.json"))
            self.assertEqual(ph_latest["generatedAt"], "2026-12-13T18:05:47Z")
            self.assertEqual(ph_latest["summary"], "fresh")
            ph_ids = [json.loads(line)["pointId"] for line in _git_ok(bare, "show", "status-data:snapshots/pipeline_health/history.jsonl").splitlines()]
            self.assertEqual(ph_ids, ["ph1", "ph2"])
            ov_latest = json.loads(_git_ok(bare, "show", "status-data:snapshots/overview/latest.json"))
            self.assertEqual(ov_latest["generatedAt"], "2026-12-13T18:05:50Z")
            meta = json.loads(_git_ok(bare, "show", "status-data:meta.json"))
            self.assertEqual(meta["updatedAt"], "2026-12-13T18:06:00Z")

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

    def test_force_orphan_keeps_single_commit_and_replaces_stale_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare, work = _init_repo_pair(root)
            d1, d2 = root / "active1", root / "active2"
            (d1 / "traces").mkdir(parents=True)
            (d1 / "traces" / "active_model_1h--old-11111111.json").write_text('{"v":1}\n', encoding="utf-8")
            r1 = _run_push("--repo-dir", str(work), "--history-dir", str(d1), "--branch", "status-active", "--force-orphan")
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(_git_ok(bare, "rev-list", "--count", "status-active"), "1")

            (d2 / "traces").mkdir(parents=True)
            (d2 / "traces" / "active_model_1h--new-22222222.json").write_text('{"v":2}\n', encoding="utf-8")
            r2 = _run_push("--repo-dir", str(work), "--history-dir", str(d2), "--branch", "status-active", "--force-orphan")
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(_git_ok(bare, "rev-list", "--count", "status-active"), "1")
            tree = _git_ok(bare, "ls-tree", "-r", "--name-only", "status-active").splitlines()
            self.assertEqual(tree, ["traces/active_model_1h--new-22222222.json"])


if __name__ == "__main__":
    unittest.main()
