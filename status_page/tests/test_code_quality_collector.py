"""Boundary unit tests for `status_page.collectors.code_quality`."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from status_page.boundaries.git_history import CommitRecord, FileStat, GitHistorySnapshot, MergeDiffRecord
from status_page.boundaries.test_runner import FileCoverageData, SuiteTiming, TestRunSnapshot
from status_page.collectors.base import CollectionContext
from status_page.collectors.code_quality import CodeQualityCollector
from status_page.models import GitMetadata, SectionCategory, SectionSnapshot, SectionStatus
from status_page.tests.fakes import FakeGitHistoryReader, FakeTestSuiteRunner, InMemoryHistoryStore

_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
_SHORT = "a1b2c3d"
_T0 = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)


def _write_synthetic_repo(root: Path, *, extra_long_fn: bool = False) -> None:
    (root / "quality" / "contract").mkdir(parents=True)
    (root / "quality" / "contract" / "layers.json").write_text(json.dumps({
        "schemaVersion": 1,
        "packages": [
            {"name": "core", "root": "core", "importRoots": ["core"], "allowedDependencies": [], "publicEntrypoints": ["core"], "entrypoints": []},
            {"name": "app", "root": "app", "importRoots": ["app"], "allowedDependencies": ["core"], "publicEntrypoints": ["app"], "entrypoints": []},
        ],
    }), encoding="utf-8")
    (root / "quality" / "contract" / "allowlist.json").write_text('{"schemaVersion": 1, "entries": []}\n', encoding="utf-8")
    (root / "core").mkdir()
    (root / "core" / "__init__.py").write_text(
        '"""Core.\n\nUser docs:\n    Core.\n\nMaintainer docs:\n    Leaf.\n"""\n__all__ = ["val"]\nval = 1\n',
        encoding="utf-8",
    )
    (root / "app").mkdir()
    body = "\n".join(f"    x += {i}" for i in range(32)) if extra_long_fn else "    return x + 1"
    (root / "app" / "__init__.py").write_text(
        f'"""App.\n\nUser docs:\n    App.\n\nMaintainer docs:\n    Uses core.\n"""\nfrom core import val\n\ndef compute(x: int) -> int:\n{body}\n    return x + val\n'
        if extra_long_fn else
        '"""App.\n\nUser docs:\n    App.\n\nMaintainer docs:\n    Uses core.\n"""\nfrom core import val\n\ndef compute(x: int) -> int:\n    return x + val\n',
        encoding="utf-8",
    )


class CodeQualityCollectorTest(unittest.TestCase):
    def _context(self, repo_dir: Path) -> CollectionContext:
        return CollectionContext(
            repo_dir=repo_dir, generated_at=_T0, trigger="push", app_version="1.0",
            git=GitMetadata(_SHA, _SHORT, _T0), history_store=InMemoryHistoryStore(),
        )

    def test_collects_full_payload_dag_coverage_hotspots_and_history_point(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_repo(root)
            history = GitHistorySnapshot(
                is_shallow=False, oldest_commit_time=_T0 - timedelta(days=30),
                commits_90d=(CommitRecord("c1", _T0 - timedelta(days=1), (FileStat("app/__init__.py", 20, 5),)),),
                latest_merge_diff=MergeDiffRecord(_SHA, _SHORT, "Merge #1", True, "+++ b/app/__init__.py\n@@ -1,0 +8,2 @@\n"),
            )
            test_run = TestRunSnapshot(
                available=True, reason=None, all_passed=True, total_tests=10, total_duration_seconds=1.2,
                suites=(SuiteTiming("app/tests", 10, 1.2, True),),
                coverage_available=True, coverage_reason=None, coverage_version="7.6.10",
                coverage_files=(FileCoverageData("app/__init__.py", (8, 9), (), ((8, 9),), (), 2, 2, 1, 1),),
            )
            collector = CodeQualityCollector(
                git_history_reader=FakeGitHistoryReader(history),
                test_runner=FakeTestSuiteRunner(test_run),
            )
            res = collector.collect(self._context(root))

        snap = res.snapshot
        self.assertEqual(snap.status, SectionStatus.OK)
        self.assertIn("100.0% branch cov", snap.summary)
        self.assertTrue(snap.payload["conformance"]["passed"])
        self.assertEqual([p["name"] for p in snap.payload["moduleDag"]["packages"]], ["core", "app"])
        self.assertEqual(snap.payload["coverage"]["overallBranchCoveragePct"], 100.0)
        self.assertEqual(snap.payload["coverage"]["diffCoverage"]["diffBranchCoveragePct"], 100.0)
        self.assertEqual(snap.payload["commitHygiene"]["pctUnderLimit"], 100.0)
        self.assertEqual(snap.payload["hotspots"]["entries"][0]["path"], "app/__init__.py")
        assert res.history_point is not None
        self.assertIn("cov7.6.10", res.history_point.metrics["toolVersionTag"])
        self.assertEqual(res.history_point.metrics["overallBranchCoveragePct"], 100.0)

    def test_degrades_gracefully_without_coverage_and_flags_conformance_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_repo(root, extra_long_fn=True)
            collector = CodeQualityCollector(
                git_history_reader=FakeGitHistoryReader(GitHistorySnapshot(True, None, (), None)),
                test_runner=FakeTestSuiteRunner(TestRunSnapshot(False, "skipped", False, 0, 0.0, (), False, "skipped", None, ())),
            )
            res = collector.collect(self._context(root))

        self.assertEqual(res.snapshot.status, SectionStatus.ERROR)
        self.assertIn("coverage n/a", res.snapshot.summary)
        self.assertFalse(res.snapshot.payload["conformance"]["passed"])
        self.assertGreater(res.snapshot.payload["conformance"]["newViolationCount"], 0)
        self.assertFalse(res.snapshot.payload["coverage"]["available"])
        self.assertFalse(res.snapshot.payload["testSpeed"]["available"])

    def test_includes_forecast_common_in_coverage_before_and_after_layers_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_repo(root)
            (root / "forecast_common").mkdir()
            (root / "forecast_common" / "__init__.py").write_text('"""Shared.\n\nUser docs:\n    Shared.\n\nMaintainer docs:\n    Leaf.\n"""\n', encoding="utf-8")
            (root / "forecast_common" / "clock.py").write_text('"""Clock.\n\nUser docs:\n    Clock.\n\nMaintainer docs:\n    Leaf.\n"""\ndef now() -> int:\n    return 1\n', encoding="utf-8")
            test_run = TestRunSnapshot(
                available=True, reason=None, all_passed=True, total_tests=4, total_duration_seconds=0.5,
                suites=(SuiteTiming("forecast_common/tests", 4, 0.5, True),),
                coverage_available=True, coverage_reason=None, coverage_version="7.6.10",
                coverage_files=(
                    FileCoverageData("forecast_common/clock.py", (1, 2), (), (), (), 2, 2, 0, 0),
                    FileCoverageData("app/__init__.py", (8,), (), (), (), 1, 1, 0, 0),
                ),
            )
            collector = CodeQualityCollector(
                git_history_reader=FakeGitHistoryReader(GitHistorySnapshot(False, _T0 - timedelta(days=5), (), None)),
                test_runner=FakeTestSuiteRunner(test_run),
            )
            res = collector.collect(self._context(root))

        pkg_covs = {p["package"]: p["branchCoveragePct"] for p in res.snapshot.payload["coverage"]["packages"]}
        self.assertEqual(pkg_covs["forecast_common"], 100.0)
        self.assertEqual(pkg_covs["app"], 100.0)

    def test_joins_mutation_snapshot_onto_hotspots_and_degrades_on_pending_stale_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_repo(root)
            history = GitHistorySnapshot(
                is_shallow=False, oldest_commit_time=_T0 - timedelta(days=30),
                commits_90d=(
                    CommitRecord("c1", _T0 - timedelta(days=1), (FileStat("app/__init__.py", 20, 5),)),
                    CommitRecord("c2", _T0 - timedelta(days=2), (FileStat("app/__init__.py", 10, 2),)),
                ),
                latest_merge_diff=None,
            )
            test_run = TestRunSnapshot(
                True, None, True, 5, 0.5, (SuiteTiming("app/tests", 5, 0.5, True),),
                True, None, "7.6.10", (FileCoverageData("app/__init__.py", (8, 9), (), ((8, 9),), (), 2, 2, 1, 1),),
            )
            collector = CodeQualityCollector(git_history_reader=FakeGitHistoryReader(history), test_runner=FakeTestSuiteRunner(test_run))
            # 1) Pending when mutation snapshot is absent.
            pending_res = collector.collect(self._context(root))
            self.assertEqual(pending_res.snapshot.payload["mutation"]["status"], "pending")
            self.assertFalse(pending_res.snapshot.payload["mutation"]["available"])

            # 2) Populated snapshot joins onto Hotspots and flags weaklyTested on <70% mutation score even with 100% branch cov.
            store = InMemoryHistoryStore()
            mut_payload = {
                "toolName": "cosmic-ray", "toolVersion": "8.3.9", "eligibleModuleCount": 4, "measuredModuleCount": 1,
                "modulesEvaluatedNow": 1, "elapsedSeconds": 12.5, "timeBudgetReached": False,
                "totalKilled": 6, "totalSurvived": 4, "totalTimeout": 0, "totalMutants": 10, "overallMutationScorePct": 60.0,
                "modules": [{
                    "path": "app/__init__.py", "package": "app", "evaluatedSha": _SHA, "evaluatedAt": "2026-12-08T10:00:00Z",
                    "killed": 6, "survived": 4, "timeout": 0, "total": 10, "mutationScorePct": 60.0,
                    "survivors": [{"line": 8, "operator": "core/Add", "summary": "- x + val | + x - val"}],
                }],
            }
            store.save_latest(SectionSnapshot("mutation", SectionCategory.QUALITY, "Mutation Testing", _T0 - timedelta(hours=4), SectionStatus.OK, "ok", mut_payload, (), 48 * 3600))
            ctx = CollectionContext(root, _T0, "push", "1.0", GitMetadata(_SHA, _SHORT, _T0), store)
            res = collector.collect(ctx)
            self.assertEqual(res.snapshot.payload["mutation"]["status"], "ok")
            self.assertEqual(res.snapshot.payload["mutation"]["coveragePct"], 25.0)
            row = res.snapshot.payload["hotspots"]["entries"][0]
            self.assertEqual(row["mutationScorePct"], 60.0)
            self.assertEqual(row["survivedCount"], 4)
            self.assertTrue(row["weaklyTested"])
            assert res.history_point is not None
            self.assertEqual(res.history_point.metrics["overallMutationScorePct"], 60.0)
            self.assertEqual(res.history_point.metrics["mutationToolVersion"], "cosmic-ray:8.3.9")

            # 3) Stale when >48h old; unavailable when payload is corrupt.
            store.save_latest(SectionSnapshot("mutation", SectionCategory.QUALITY, "Mutation Testing", _T0 - timedelta(hours=72), SectionStatus.OK, "old", mut_payload, (), 48 * 3600))
            self.assertEqual(collector.collect(ctx).snapshot.payload["mutation"]["status"], "stale")
            store.save_latest(SectionSnapshot("mutation", SectionCategory.QUALITY, "Mutation Testing", _T0, SectionStatus.OK, "bad", {"toolName": ""}, (), 48 * 3600))
            corrupt_mut = collector.collect(ctx).snapshot.payload["mutation"]
            self.assertEqual(corrupt_mut["status"], "unavailable")
            self.assertFalse(corrupt_mut["available"])


if __name__ == "__main__":
    unittest.main()
