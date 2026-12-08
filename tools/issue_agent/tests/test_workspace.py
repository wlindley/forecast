import subprocess
import tempfile
import unittest
from pathlib import Path

from issue_agent.workspace import COPIED_CONFIG_KEYS, GitCloneWorkspace, StaticWorkspace


def _git(*args: str, cwd: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


class FakeGit:
    """Hand-written fake of the git subprocess boundary."""

    def __init__(self, *, origin="https://github.com/wlindley/forecast.git",
                 config=None, fail_on=None, config_rc=None):
        self.origin = origin
        self.config = dict(config or {})
        self.fail_on = fail_on
        self.config_rc = config_rc or {}
        self.calls = []

    def __call__(self, argv, cwd=None, env=None):
        self.calls.append((list(argv), cwd, env))
        if self.fail_on and argv[:len(self.fail_on)] == list(self.fail_on):
            return subprocess.CompletedProcess(argv, 128, "", "boom")
        if argv == ["remote", "get-url", "origin"]:
            return subprocess.CompletedProcess(argv, 0, self.origin + "\n", "")
        if argv[:3] == ["config", "--local", "--get"]:
            key = argv[3]
            if key in self.config_rc:
                return subprocess.CompletedProcess(argv, self.config_rc[key], "", "err")
            if key in self.config:
                return subprocess.CompletedProcess(argv, 0, self.config[key] + "\n", "")
            return subprocess.CompletedProcess(argv, 1, "", "")
        if argv[:2] == ["clone", "--local"]:
            Path(argv[3]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(argv, 0, "", "")


class StaticWorkspaceTest(unittest.TestCase):
    def test_yields_fixed_cwd(self):
        with StaticWorkspace("/repo").open("issue-1") as cwd:
            self.assertEqual(cwd, "/repo")

    def test_rejects_blank_cwd(self):
        for bad in ("", "   "):
            with self.assertRaises(ValueError):
                StaticWorkspace(bad)


class GitCloneWorkspaceTest(unittest.TestCase):
    def test_rejects_blank_source_cwd(self):
        for bad in ("", "   "):
            with self.assertRaises(ValueError):
                GitCloneWorkspace(bad)

    def test_clones_repoints_origin_copies_present_config_fetches_and_cleans_up(self):
        fake = FakeGit(config={
            "user.name": "forecast-agent[bot]",
            "credential.https://github.com.helper": "!gh auth git-credential",
        })
        env_seen = {"GH_TOKEN": "tok-1"}
        ws = GitCloneWorkspace("/src", run=fake, env_factory=lambda: env_seen)
        with ws.open("issue-20") as clone_dir:
            self.assertTrue(Path(clone_dir).is_dir())
            root_dir = Path(clone_dir).parent
        self.assertFalse(root_dir.exists())

        argvs = [c[0] for c in fake.calls]
        self.assertIn(["clone", "--local", "/src", clone_dir], argvs)
        self.assertIn(["remote", "set-url", "origin", fake.origin], argvs)
        self.assertIn(["config", "--local", "user.name", "forecast-agent[bot]"], argvs)
        self.assertIn(["config", "--local", "credential.https://github.com.helper",
                       "!gh auth git-credential"], argvs)
        self.assertFalse(any(a[:3] == ["config", "--local", "user.email"] for a in argvs))
        self.assertEqual(argvs[-1], ["fetch", "origin"])
        self.assertEqual(fake.calls[-1][1], clone_dir)
        self.assertEqual(fake.calls[-1][2], env_seen)

    def test_cleans_up_temp_dir_on_caller_exception(self):
        fake = FakeGit()
        ws = GitCloneWorkspace("/src", run=fake)
        root_dir = None
        with self.assertRaises(RuntimeError):
            with ws.open("pr-5") as clone_dir:
                root_dir = Path(clone_dir).parent
                raise RuntimeError("worker failed")
        self.assertIsNotNone(root_dir)
        assert root_dir is not None
        self.assertFalse(root_dir.exists())

    def test_cleans_up_and_raises_on_git_failure(self):
        with tempfile.TemporaryDirectory() as td:
            fake = FakeGit(fail_on=["fetch"])
            ws = GitCloneWorkspace("/src", run=fake, base_dir=td)
            with self.assertRaisesRegex(RuntimeError, "fetch"):
                with ws.open("issue-9"):
                    pass
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_unexpected_config_get_error_raises(self):
        fake = FakeGit(config_rc={COPIED_CONFIG_KEYS[0]: 128})
        ws = GitCloneWorkspace("/src", run=fake)
        with self.assertRaisesRegex(RuntimeError, "config"):
            with ws.open("issue-3"):
                pass

    def test_empty_origin_url_raises_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as td:
            ws = GitCloneWorkspace("/src", run=FakeGit(origin=""), base_dir=td)
            with self.assertRaisesRegex(RuntimeError, "origin"):
                with ws.open("../weird/id"):
                    pass
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_concurrent_real_clones_checkout_main_and_push_distinct_branches(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            bare, src = str(base / "origin.git"), str(base / "source")
            _git("init", "--bare", "-b", "main", bare)
            _git("clone", bare, src)
            _git("config", "--local", "user.name", "Bot", cwd=src)
            _git("config", "--local", "user.email", "bot@example.test", cwd=src)
            (Path(src) / "f.txt").write_text("init\n")
            _git("add", "f.txt", cwd=src)
            _git("commit", "-m", "init", cwd=src)
            _git("push", "-u", "origin", "main", cwd=src)

            ws = GitCloneWorkspace(src, base_dir=str(base / "work"))
            (base / "work").mkdir()
            with ws.open("issue-1") as w1, ws.open("issue-2") as w2:
                self.assertNotEqual(w1, w2)
                for work, branch in ((w1, "issue-1-a"), (w2, "issue-2-b")):
                    _git("checkout", "main", cwd=work)
                    _git("checkout", "-b", branch, cwd=work)
                    (Path(work) / f"{branch}.txt").write_text("ok\n")
                    _git("add", ".", cwd=work)
                    _git("commit", "-m", branch, cwd=work)
                    _git("push", "origin", branch, cwd=work)
            self.assertEqual(list((base / "work").iterdir()), [])
            refs = _git("branch", "--list", cwd=bare)
            self.assertIn("issue-1-a", refs)
            self.assertIn("issue-2-b", refs)


if __name__ == "__main__":
    unittest.main()
