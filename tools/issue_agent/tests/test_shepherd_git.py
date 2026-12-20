from __future__ import annotations

import subprocess
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

from issue_agent.boundaries import MergeOutcomeKind, StalePullRequestError
from issue_agent.conflict_check import verify_trivial_merge
from issue_agent.shepherd_git import GitShepherdRepo
from issue_agent.shepherd_policy import is_workflow_path


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _init_repo_pair(root: Path) -> tuple[Path, Path]:
    bare = root / "origin.git"
    work = root / "work"
    _git(root, "init", "--bare", "-b", "main", str(bare))
    _git(root, "clone", str(bare), str(work))
    _git(work, "config", "user.name", "Test Bot")
    _git(work, "config", "user.email", "bot@example.test")
    (work / "clean.py").write_text("CLEAN = 1\n")
    (work / "app.py").write_text("from m import a, b\n")
    _git(work, "add", "-A")
    _git(work, "commit", "-m", "base")
    _git(work, "push", "-u", "origin", "main")
    return bare, work


class GitShepherdRepoTest(unittest.TestCase):
    def test_clean_merge_push_and_workflow_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            _git(work, "checkout", "-b", "pr-branch")
            (work / ".github" / "workflows").mkdir(parents=True)
            (work / ".github" / "workflows" / "x.yml").write_text("name: x\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "add workflow")
            _git(work, "push", "-u", "origin", "pr-branch")

            _git(work, "checkout", "main")
            (work / "main_only.py").write_text("M = 1\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "main advance")
            _git(work, "push", "origin", "main")

            head = repo.checkout_branch(str(work), "pr-branch")
            self.assertFalse(repo.is_ancestor(str(work), "origin/main", "HEAD"))
            changed = repo.changed_files(str(work), "origin/main...HEAD")
            self.assertTrue(any(is_workflow_path(p) for p in changed))
            self.assertEqual(repo.start_merge(str(work), "origin/main"), MergeOutcomeKind.CLEAN)
            merged_sha = repo.commit_merge(str(work))
            self.assertNotEqual(merged_sha, head)
            repo.push_branch(str(work), "pr-branch")
            self.assertEqual(_git(work, "rev-parse", "origin/pr-branch"), merged_sha)

    def test_text_conflict_snapshot_and_real_tree_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            _git(work, "checkout", "-b", "pr-branch")
            (work / "app.py").write_text("from m import a, b, c\n")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "add c")
            _git(work, "push", "-u", "origin", "pr-branch")

            _git(work, "checkout", "main")
            (work / "app.py").write_text("from m import a, b, d\n")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "add d")
            _git(work, "push", "origin", "main")
            main_sha = _git(work, "rev-parse", "origin/main")

            ours_sha = repo.checkout_branch(str(work), "pr-branch")
            self.assertEqual(repo.start_merge(str(work), "origin/main"), MergeOutcomeKind.CONFLICT)
            snap = repo.snapshot_merge(str(work), ours_sha, main_sha)
            self.assertEqual(snap.conflicted_paths, frozenset({"app.py"}))
            self.assertEqual(snap.structural_conflicts, ())
            self.assertIn("clean.py", snap.clean_blobs)

            (work / "app.py").write_text("from m import a, b, c, d\n")
            merged_sha = repo.commit_merge(str(work))
            state = repo.inspect_resolution(str(work), snap.conflicted_paths)
            self.assertEqual(state.head_oid, merged_sha)
            self.assertEqual(state.parents, (ours_sha, main_sha))
            self.assertEqual(state.unmerged_paths, ())
            self.assertEqual(state.untracked_files, ())
            check = verify_trivial_merge(snap, state.blobs, state.resolved_texts)
            self.assertTrue(check.is_trivial, check.reasons)

    def test_structural_conflicts_delete_modify_and_add_add_and_abort(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            _git(work, "checkout", "-b", "pr-branch")
            (work / "clean.py").unlink()
            (work / "both.py").write_text("OURS = 1\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "delete clean and add both")
            _git(work, "push", "-u", "origin", "pr-branch")

            _git(work, "checkout", "main")
            (work / "clean.py").write_text("CLEAN = 2\n")
            (work / "both.py").write_text("THEIRS = 2\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "modify clean and add both")
            _git(work, "push", "origin", "main")
            main_sha = _git(work, "rev-parse", "origin/main")

            ours_sha = repo.checkout_branch(str(work), "pr-branch")
            self.assertEqual(repo.start_merge(str(work), "origin/main"), MergeOutcomeKind.CONFLICT)
            snap = repo.snapshot_merge(str(work), ours_sha, main_sha)
            reasons = {c.path: c.reason for c in snap.structural_conflicts}
            self.assertEqual(reasons["clean.py"], "delete/modify conflict")
            self.assertEqual(reasons["both.py"], "add/add conflict")
            repo.abort_merge(str(work))
            repo.abort_merge(str(work))
            self.assertEqual(_git(work, "rev-parse", "HEAD"), ours_sha)

    def test_identical_add_add_and_clean_test_adaptation_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            _git(work, "checkout", "-b", "pr-branch")
            (work / "same.py").write_text("SAME = 1\n")
            (work / "pkg" / "tests").mkdir(parents=True)
            (work / "pkg" / "tests" / "test_x.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n        save(ref)\n        self.assertEqual(1, 2)\n"
            )
            (work / "app.py").write_text("from m import a, b, c\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "pr changes")
            _git(work, "push", "-u", "origin", "pr-branch")

            _git(work, "checkout", "main")
            (work / "same.py").write_text("SAME = 1\n")
            (work / "app.py").write_text("from m import a, b, d\n")
            _git(work, "add", "-A")
            _git(work, "commit", "-m", "main changes")
            _git(work, "push", "origin", "main")
            main_sha = _git(work, "rev-parse", "origin/main")

            ours_sha = repo.checkout_branch(str(work), "pr-branch")
            self.assertEqual(repo.start_merge(str(work), "origin/main"), MergeOutcomeKind.CONFLICT)
            snap = repo.snapshot_merge(str(work), ours_sha, main_sha)
            self.assertEqual(snap.structural_conflicts, ())

            (work / "app.py").write_text("from m import a, b, c, d\n")
            (work / "pkg" / "tests" / "test_x.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n        save((ref,))\n        self.assertEqual(1, 2)\n"
            )
            repo.commit_merge(str(work))
            state = repo.inspect_resolution(str(work), snap.conflicted_paths, snap.clean_blobs)
            self.assertIn("pkg/tests/test_x.py", state.clean_before_texts)
            check = verify_trivial_merge(
                snap, state.blobs, state.resolved_texts, clean_before_texts=state.clean_before_texts
            )
            self.assertTrue(check.is_trivial, check.reasons)

    def test_snapshot_merge_classifies_identical_vs_binary_add_add(self) -> None:
        oid_txt = "1" * 40
        oid_bin = "2" * 40
        ls_files = (
            f"100644 {oid_txt} 2\tsame.py\0"
            f"100644 {oid_txt} 3\tsame.py\0"
            f"100644 {oid_bin} 2\timg.bin\0"
            f"100644 {oid_bin} 3\timg.bin\0"
        )

        def fake_run(
            argv: list[str], cwd: str | None = None, env: Mapping[str, str] | None = None
        ) -> subprocess.CompletedProcess[str]:
            del cwd, env
            if argv[0] == "merge-base":
                return subprocess.CompletedProcess(argv, 0, "b" * 40 + "\n", "")
            if argv[:2] == ["ls-files", "-s"]:
                return subprocess.CompletedProcess(argv, 0, ls_files, "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        blobs = {oid_txt: b"X = 1\n", oid_bin: b"\x00\x01"}
        repo = GitShepherdRepo(run=fake_run, read_blob=lambda _cwd, oid: blobs[oid])
        snap = repo.snapshot_merge("/w", "a" * 40, "c" * 40)
        self.assertEqual(snap.identical_add_blobs, {"same.py": ("100644", oid_txt)})
        self.assertEqual([(c.path, c.reason) for c in snap.structural_conflicts], [("img.bin", "binary conflict")])

    def test_commit_all_returns_none_when_clean_and_commits_when_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            self.assertIsNone(repo.commit_all(str(work), "noop"))
            (work / "app.py").write_text("fixed\n")
            sha = repo.commit_all(str(work), "fix ci")
            self.assertIsNotNone(sha)
            self.assertEqual(_git(work, "rev-parse", "HEAD"), sha)

    def test_checkout_missing_remote_branch_raises_stale_pr_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work = _init_repo_pair(Path(td))
            repo = GitShepherdRepo()
            with self.assertRaises(StalePullRequestError):
                repo.checkout_branch(str(work), "deleted-after-merge")


if __name__ == "__main__":
    unittest.main()
