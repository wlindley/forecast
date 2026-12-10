"""End-to-end boundary tests for `mutation_testing.{pipeline,snapshot_builder,cli}`."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecast_common.testing import FakeClock
from status_page import CommitRecord, FileStat, FileSystemHistoryStore, GitHistorySnapshot, GitMetadata

from mutation_testing import (
    ModuleMutationOutcome,
    MutationConfig,
    SurvivingMutant,
    run_mutation_pipeline,
)
from mutation_testing.cli import main
from mutation_testing.tests.fakes import FakeGitHistoryReader, FakeGitReader, FakeMutationRunner

_SHA = "0123456789abcdef0123456789abcdef01234567"
_NOW = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)


def _setup_repo(root: Path) -> None:
    layers = {"schemaVersion": 1, "packages": [
        {"name": "status_page", "root": "status_page", "importRoots": ["status_page"], "allowedDependencies": [], "publicEntrypoints": ["status_page"], "entrypoints": []},
    ]}
    for rel, content in (
        ("quality/contract/layers.json", json.dumps(layers)),
        ("quality/contract/allowlist.json", json.dumps({"schemaVersion": 1, "entries": []})),
        ("status_page/__init__.py", ""),
        ("status_page/hot.py", "def f(x: int) -> int:\n    return x + 1\n"),
        ("status_page/cold.py", "def g(x: int) -> int:\n    return x - 1\n"),
        ("status_page/tests/__init__.py", ""),
        ("status_page/tests/test_all.py", "def test_ok(): assert True\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _git_fixtures() -> tuple[FakeGitReader, FakeGitHistoryReader]:
    git = FakeGitReader(GitMetadata(_SHA, _SHA[:7], _NOW))
    commits = tuple(
        CommitRecord(_SHA, _NOW - timedelta(days=i), (FileStat("status_page/hot.py", 10, 2, False),))
        for i in range(1, 5)
    )
    return git, FakeGitHistoryReader(GitHistorySnapshot(False, _NOW - timedelta(days=30), commits, None))


class PipelineAndCliTest(unittest.TestCase):
    def test_rotation_persistence_cache_skip_and_deleted_file_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, hist_dir = Path(tmp) / "repo", Path(tmp) / "history"
            _setup_repo(repo)
            git, git_hist = _git_fixtures()
            clock = FakeClock(_NOW)
            outcomes = {
                "status_page/hot.py": ModuleMutationOutcome(8, 2, 0, 1, (SurvivingMutant(2, "core/Add", "- x + 1 | + x - 1"),)),
                "status_page/cold.py": ModuleMutationOutcome(5, 0, 0, 0, ()),
            }
            runner = FakeMutationRunner(outcomes)
            cfg = MutationConfig(repo_dir=repo, history_dir=hist_dir, max_modules=1)
            res1 = run_mutation_pipeline(cfg, runner=runner, clock=clock, git_reader=git, git_history_reader=git_hist)
            self.assertEqual([c.module_path for c in runner.calls], ["status_page/hot.py"])
            self.assertEqual(res1.modules_evaluated_now, 1)
            self.assertEqual(res1.snapshot.payload["overallMutationScorePct"], 80.0)
            self.assertTrue((hist_dir / "snapshots/mutation/latest.json").is_file())
            self.assertTrue((hist_dir / "snapshots/mutation/history.jsonl").is_file())

            # Second run skips fresh hot.py and evaluates cold.py; deleting cold.py prunes it on run 3.
            clock.advance(3600)
            res2 = run_mutation_pipeline(MutationConfig(repo_dir=repo, history_dir=hist_dir), runner=runner, clock=clock, git_reader=git, git_history_reader=git_hist)
            self.assertEqual(res2.modules_skipped_fresh, 1)
            self.assertEqual(res2.modules_evaluated_now, 1)
            self.assertEqual(res2.snapshot.payload["measuredModuleCount"], 2)

            (repo / "status_page/cold.py").unlink()
            clock.advance(3600)
            res3 = run_mutation_pipeline(MutationConfig(repo_dir=repo, history_dir=hist_dir), runner=runner, clock=clock, git_reader=git, git_history_reader=git_hist)
            self.assertEqual(res3.snapshot.payload["measuredModuleCount"], 1)
            self.assertEqual(len(FileSystemHistoryStore(hist_dir).load_history("mutation")), 3)

    def test_time_budget_cutoff_and_partial_timeout_preserve_prior_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, hist_dir = Path(tmp) / "repo", Path(tmp) / "history"
            _setup_repo(repo)
            git, git_hist = _git_fixtures()
            clock, ticks = FakeClock(_NOW), [0.0]

            def advance_monotonic() -> float:
                return ticks[0]

            def on_run(_req: object) -> None:
                ticks[0] += 65.0

            outcomes = {
                "status_page/hot.py": ModuleMutationOutcome(9, 1, 0, 0, (SurvivingMutant(2, "op", "s"),)),
                "status_page/cold.py": ModuleMutationOutcome(4, 1, 0, 0, ()),
            }
            runner = FakeMutationRunner(outcomes, on_run=on_run)
            res = run_mutation_pipeline(
                MutationConfig(repo_dir=repo, history_dir=hist_dir, time_budget_minutes=1),
                runner=runner, clock=clock, git_reader=git, git_history_reader=git_hist, monotonic=advance_monotonic,
            )
            self.assertTrue(res.time_budget_reached)
            self.assertEqual(res.modules_evaluated_now, 1)

            # Force re-run where hot.py times out mid-module: prior 90.0% cached record stays intact.
            timeout_runner = FakeMutationRunner({
                "status_page/hot.py": ModuleMutationOutcome(0, 0, 0, 0, (), timed_out_budget=True),
                "status_page/cold.py": ModuleMutationOutcome(0, 0, 0, 0, (), timed_out_budget=True),
            })
            clock.advance(20 * 86400)
            res_to = run_mutation_pipeline(
                MutationConfig(repo_dir=repo, history_dir=hist_dir, force=True),
                runner=timeout_runner, clock=clock, git_reader=git, git_history_reader=git_hist,
            )
            self.assertTrue(res_to.time_budget_reached)
            self.assertEqual(res_to.modules_evaluated_now, 0)
            self.assertEqual(res_to.snapshot.payload["modules"][0]["mutationScorePct"], 90.0)

    def test_cli_plan_json_and_run_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, hist_dir = Path(tmp) / "repo", Path(tmp) / "history"
            _setup_repo(repo)
            git, git_hist = _git_fixtures()
            runner = FakeMutationRunner({
                "status_page/hot.py": ModuleMutationOutcome(4, 1, 0, 0, ()),
                "status_page/cold.py": ModuleMutationOutcome(4, 0, 0, 0, ()),
            })
            plan_out = io.StringIO()
            rc_plan = main(
                ["plan", "--repo-dir", str(repo), "--history-dir", str(hist_dir), "--json"],
                stream=plan_out, runner=runner, clock=FakeClock(_NOW), git_history_reader=git_hist,
            )
            self.assertEqual(rc_plan, 0)
            self.assertEqual(json.loads(plan_out.getvalue())["due"][0]["path"], "status_page/hot.py")

            run_out = io.StringIO()
            rc_run = main(
                ["run", "--repo-dir", str(repo), "--history-dir", str(hist_dir), "--max-modules", "1", "--no-write-history"],
                stream=run_out, runner=runner, clock=FakeClock(_NOW), git_reader=git, git_history_reader=git_hist,
            )
            self.assertEqual(rc_run, 0)
            self.assertEqual(json.loads(run_out.getvalue())["modulesEvaluatedNow"], 1)
            self.assertFalse((hist_dir / "snapshots/mutation/latest.json").exists())


if __name__ == "__main__":
    unittest.main()
