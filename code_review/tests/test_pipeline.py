from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from code_review.boundaries import JudgeResult
from code_review.cli import main as cli_main
from code_review.pipeline import ReviewConfig, run_review_pipeline
from code_review.telemetry import QuotaUsage, TokenUsage
from code_review.tests.fakes import FakeGitHistoryReader, FakeGitReader, FakeJudgeRunner, FakeQuotaReader
from forecast_common.testing import FakeClock
from status_page import CommitRecord, FileStat, FileSystemHistoryStore, GitHistorySnapshot, GitMetadata


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root: Path) -> None:
    layers = {"schemaVersion": 1, "packages": [
        {"name": "app", "root": "app", "importRoots": ["app"], "allowedDependencies": [], "publicEntrypoints": ["app"], "entrypoints": []},
    ]}
    _write(root / "quality/contract/layers.json", json.dumps(layers))
    _write(root / "quality/contract/allowlist.json", json.dumps({"schemaVersion": 1, "entries": []}))
    _write(root / "app/__init__.py", '"""App.\n\nUser docs:\n    App.\n\nMaintainer docs:\n    App.\n"""\n')
    body = "\n".join(f"    acc += {i}" for i in range(1, 55))
    for name in ("hot", "cold"):
        src = f'"""Mod {name}.\n\nUser docs:\n    {name}.\n\nMaintainer docs:\n    {name}.\n"""\ndef work_{name}(x: int) -> int:\n    acc = x\n{body}\n    return acc\n'
        _write(root / f"app/{name}.py", src)
    _write(root / "app/tests/__init__.py", "")
    _write(root / "app/tests/test_hot.py", "import unittest\nfrom app.hot import work_hot\nclass T(unittest.TestCase):\n    def test_hot(self) -> None:\n        self.assertGreater(work_hot(1), 10)\n")


def _scripted_handler(levels: dict[str, int], *, bad_quote_first: bool = False) -> Any:
    attempts = {"a": 0}
    def _handle(prompt: str, schema: Mapping[str, Any], _model: str | None) -> JudgeResult:
        props = schema.get("properties", {})
        if "d1_module_depth" in props:
            attempts["a"] += 1
            path = "app/hot.py" if "app/hot.py" in prompt else "app/cold.py"
            quote = "WRONG QUOTE" if (bad_quote_first and attempts["a"] == 1) else f'"""Mod {"hot" if path.endswith("hot.py") else "cold"}."""'
            if quote.endswith('"""') and not bad_quote_first:
                quote = f'def work_{"hot" if path.endswith("hot.py") else "cold"}(x: int) -> int:'
            elif bad_quote_first and attempts["a"] > 1:
                quote = f'def work_{"hot" if path.endswith("hot.py") else "cold"}(x: int) -> int:'
            line_no = 9
            finding = {"path": path, "startLine": line_no, "endLine": line_no, "quote": quote, "claim": "Typed fn.", "polarity": "strength"}
            return JudgeResult(
                True, "claude-opus-5-5-medium",
                {"d1_module_depth": {"findings": [finding], "level": levels["d1"]},
                 "d2_cohesion_stamina": {"findings": [], "level": levels["d2"]},
                 "d4_interface_ergonomics": {"findings": [], "level": levels["d4"]}},
                TokenUsage(10_000, 1_000, 0),
            )
        return JudgeResult(
            True, "claude-opus-5-5-medium",
            {"d3_test_discipline": {"findings": [], "level": levels["d3"]}},
            TokenUsage(4_000, 500, 0),
        )
    return _handle


class PipelineAndCliTest(unittest.TestCase):
    def test_hotspot_order_retry_cache_preservation_and_flip_rate_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, hist = Path(tmp) / "repo", Path(tmp) / "history"
            _make_repo(root)
            t1 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
            git1 = GitMetadata("1111111111111111111111111111111111111111", "1111111", t1)
            commits = (CommitRecord("1111111", t1 - timedelta(days=1), (FileStat("app/hot.py", 40, 10),)),)
            git_hist = FakeGitHistoryReader(GitHistorySnapshot(False, t1 - timedelta(days=20), commits, None))
            quota = FakeQuotaReader([QuotaUsage(20.0, 10.0)])

            judge1 = FakeJudgeRunner(handler=_scripted_handler({"d1": 4, "d2": 3, "d3": 4, "d4": 4}, bad_quote_first=True))
            res1 = run_review_pipeline(
                ReviewConfig(root, hist, max_units=1, audit_units=1),
                judge=judge1, quota_reader=quota, clock=FakeClock(t1),
                git_reader=FakeGitReader(git1), git_history_reader=git_hist, rng=random.Random(1),
            )
            self.assertEqual(res1.evaluated_now, 1)
            self.assertEqual(res1.audited_now, 0)
            self.assertEqual(len(judge1.calls), 3)
            mods1 = res1.snapshot.payload["modules"]
            self.assertEqual([m["path"] for m in mods1], ["app/hot.py"])
            self.assertEqual(mods1[0]["evaluatedSha"], git1.sha)
            self.assertEqual(mods1[0]["scores"]["d1_module_depth"]["findings"][0]["startLine"], 9)

            t2 = t1 + timedelta(days=31)
            git2 = GitMetadata("2222222222222222222222222222222222222222", "2222222", t2)
            judge2 = FakeJudgeRunner(handler=_scripted_handler({"d1": 2, "d2": 3, "d3": 4, "d4": 4}))
            res2 = run_review_pipeline(
                ReviewConfig(root, hist, max_units=8, audit_units=1),
                judge=judge2, quota_reader=quota, clock=FakeClock(t2),
                git_reader=FakeGitReader(git2), git_history_reader=git_hist, rng=random.Random(2),
            )
            self.assertEqual(res2.cache_hits, 1)
            self.assertEqual(res2.evaluated_now, 1)
            self.assertEqual(res2.audited_now, 1)
            by_path = {m["path"]: m for m in res2.snapshot.payload["modules"]}
            self.assertEqual(by_path["app/hot.py"]["evaluatedSha"], git1.sha)
            self.assertEqual(by_path["app/hot.py"]["scores"]["d1_module_depth"]["level"], 4)
            self.assertEqual(by_path["app/cold.py"]["scores"]["d3_test_discipline"]["anchorLabel"], "Untested")
            self.assertIsNone(by_path["app/cold.py"]["scores"]["d3_test_discipline"]["level"])
            health = res2.snapshot.payload["judgeHealth"]
            self.assertEqual(health["flipRate30dPct"], 100.0)
            self.assertEqual(health["auditComparisons30d"], 1)
            d1_meta = res2.snapshot.payload["dimensions"][0]
            self.assertIsNotNone(d1_meta["distributionDelta30d"])
            self.assertIsNotNone(FileSystemHistoryStore(hist).load_latest("code_review"))

    def test_claude_quota_cap_unavailable_and_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, hist = Path(tmp) / "repo", Path(tmp) / "history"
            _make_repo(root)
            now = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)
            git = GitMetadata("3333333333333333333333333333333333333333", "3333333", now)
            git_hist = FakeGitHistoryReader(GitHistorySnapshot(False, now - timedelta(days=5), (), None))
            judge = FakeJudgeRunner(handler=_scripted_handler({"d1": 4, "d2": 4, "d3": 4, "d4": 4}))

            capped = run_review_pipeline(
                ReviewConfig(root, hist, max_claude_quota_pct=75.0),
                judge=judge, quota_reader=FakeQuotaReader([QuotaUsage(76.0, 20.0)]),
                clock=FakeClock(now), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertTrue(capped.quota_capped)
            self.assertFalse(capped.quota_unavailable)
            self.assertEqual(capped.evaluated_now, 0)
            self.assertEqual(capped.snapshot.status.value, "error")
            self.assertEqual(len(judge.calls), 0)

            unavail = run_review_pipeline(
                ReviewConfig(root, hist, max_claude_quota_pct=75.0),
                judge=judge, quota_reader=FakeQuotaReader([QuotaUsage(None, None, 10.0, 5.0)]),
                clock=FakeClock(now), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertTrue(unavail.quota_capped)
            self.assertTrue(unavail.quota_unavailable)
            self.assertEqual(unavail.snapshot.status.value, "error")
            self.assertIn("quota telemetry unavailable", unavail.snapshot.summary)

            buf = io.StringIO()
            self.assertEqual(cli_main(["rubric-info"], stream=buf), 0)
            self.assertEqual(json.loads(buf.getvalue())["rubricVersion"], "1.0.0")

            run_buf = io.StringIO()
            rc = cli_main(
                ["run", "--repo-dir", str(root), "--history-dir", str(hist), "--max-units", "1"],
                stream=run_buf, judge=judge, quota_reader=FakeQuotaReader([QuotaUsage(10.0, 5.0)]),
                clock=FakeClock(now), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(rc, 0)
            out_json = json.loads(run_buf.getvalue())
            self.assertEqual(out_json["status"], "ok")
            self.assertEqual(out_json["evaluatedNow"], 1)
            self.assertFalse(out_json["quotaCapped"])
            self.assertFalse(out_json["quotaUnavailable"])

    def test_staleness_and_judge_failure_status_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, hist = Path(tmp) / "repo", Path(tmp) / "history"
            _make_repo(root)
            t1 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
            git = GitMetadata("4444444444444444444444444444444444444444", "4444444", t1)
            git_hist = FakeGitHistoryReader(GitHistorySnapshot(False, t1 - timedelta(days=5), (), None))
            ok_judge = FakeJudgeRunner(handler=_scripted_handler({"d1": 4, "d2": 4, "d3": 4, "d4": 4}))

            seed = run_review_pipeline(
                ReviewConfig(root, hist, max_units=1, audit_units=0),
                judge=ok_judge, quota_reader=FakeQuotaReader([QuotaUsage(10.0, 5.0)]),
                clock=FakeClock(t1), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(seed.snapshot.status.value, "ok")

            stale_res = run_review_pipeline(
                ReviewConfig(root, hist, max_units=1, audit_units=0),
                judge=ok_judge, quota_reader=FakeQuotaReader([QuotaUsage(80.0, 5.0)]),
                clock=FakeClock(t1 + timedelta(hours=80)), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(stale_res.snapshot.status.value, "stale")
            self.assertIn("stale (80.0h", stale_res.snapshot.summary)

            old_err = run_review_pipeline(
                ReviewConfig(root, hist, max_units=1, audit_units=0),
                judge=ok_judge, quota_reader=FakeQuotaReader([QuotaUsage(80.0, 5.0)]),
                clock=FakeClock(t1 + timedelta(days=8)), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(old_err.snapshot.status.value, "error")
            self.assertIn("stale for 8.0d", old_err.snapshot.summary)

            fail_judge = FakeJudgeRunner(handler=lambda _p, _s, _m: JudgeResult(False, "claude-opus-5-5-medium", error="boom"))
            fail_res = run_review_pipeline(
                ReviewConfig(root, hist, max_units=1, audit_units=0),
                judge=fail_judge, quota_reader=FakeQuotaReader([QuotaUsage(10.0, 5.0)]),
                clock=FakeClock(t1 + timedelta(hours=24)), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(fail_res.snapshot.status.value, "error")
            self.assertEqual(fail_res.failed_now, 1)
            self.assertIn("judge failed all attempts", fail_res.snapshot.summary)

            finish = run_review_pipeline(
                ReviewConfig(root, hist, max_units=2, audit_units=0),
                judge=ok_judge, quota_reader=FakeQuotaReader([QuotaUsage(10.0, 5.0)]),
                clock=FakeClock(t1 + timedelta(hours=24)), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(finish.snapshot.status.value, "ok")

            idle = run_review_pipeline(
                ReviewConfig(root, hist, max_units=2, audit_units=0),
                judge=ok_judge, quota_reader=FakeQuotaReader([QuotaUsage(10.0, 5.0)]),
                clock=FakeClock(t1 + timedelta(days=10)), git_reader=FakeGitReader(git), git_history_reader=git_hist,
            )
            self.assertEqual(idle.cache_misses, 0)
            self.assertEqual(idle.snapshot.status.value, "ok")


if __name__ == "__main__":
    unittest.main()
