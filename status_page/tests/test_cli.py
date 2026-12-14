from __future__ import annotations

import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from forecast_common.testing import FakeClock
from status_page.boundaries import GitReader, GitReadError
from status_page.cli import main
from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.collectors.external import ExternalSnapshotCollector
from status_page.collectors.overview import OverviewCollector
from status_page.history_store import FileSystemHistoryStore
from status_page.models import GitMetadata, HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus
from status_page.registry import CollectorRegistry, create_default_registry
from status_page.tests.fakes import FakeGitReader, FakeHttpFetcher

_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
_SHORT = "a1b2c3d"
_T0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 8, 4, 0, 0, tzinfo=timezone.utc)


class _ErrorGitReader(GitReader):
    def read_head(self, repo_dir: Path) -> GitMetadata:
        raise GitReadError("not a git repository")


class _CrashCollector(SectionCollector):
    @property
    def descriptor(self) -> SectionDescriptor:
        return SectionDescriptor(
            section_id="crash",
            category=SectionCategory.OPS,
            title="Crash",
            description="Always fails.",
            mode="in_ci",
        )

    def collect(self, context: CollectionContext) -> CollectionResult:
        raise RuntimeError("boom")


class StatusPageCliTest(unittest.TestCase):
    def test_build_and_validate_subcommands_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "dist"
            hist_dir = root / "history"
            out = io.StringIO()
            err = io.StringIO()

            code = main(
                [
                    "build",
                    "--repo-dir",
                    str(root),
                    "--out-dir",
                    str(out_dir),
                    "--history-dir",
                    str(hist_dir),
                    "--trigger",
                    "schedule",
                    "--app-version",
                    "2.0.0",
                ],
                clock=FakeClock(_T1),
                git_reader=FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
                stream=out,
                err_stream=err,
            )
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn("Built 7 sections", out.getvalue())
            self.assertEqual(err.getvalue(), "")

            val_out = io.StringIO()
            val_err = io.StringIO()
            val_code = main(["validate", "--out-dir", str(out_dir)], stream=val_out, err_stream=val_err)
            self.assertEqual(val_code, 0, val_err.getvalue())
            self.assertIn("Valid bundle: 7 sections", val_out.getvalue())

    def test_validate_returns_nonzero_on_corrupted_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            err = io.StringIO()
            code = main(["validate", "--out-dir", tmp], stream=out, err_stream=err)
            self.assertEqual(code, 1)
            self.assertIn("Missing manifest file", err.getvalue())

    def test_build_returns_nonzero_on_git_error_and_strict_collector_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            err = io.StringIO()
            code = main(
                ["build", "--out-dir", str(root / "o"), "--history-dir", str(root / "h")],
                clock=FakeClock(_T1),
                git_reader=_ErrorGitReader(),
                stream=io.StringIO(),
                err_stream=err,
            )
            self.assertEqual(code, 1)
            self.assertIn("not a git repository", err.getvalue())

            strict_err = io.StringIO()
            strict_code = main(
                [
                    "build",
                    "--out-dir",
                    str(root / "o2"),
                    "--history-dir",
                    str(root / "h2"),
                    "--strict",
                ],
                clock=FakeClock(_T1),
                git_reader=FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
                registry=CollectorRegistry((_CrashCollector(),)),
                stream=io.StringIO(),
                err_stream=strict_err,
            )
            self.assertEqual(strict_code, 1)
            self.assertIn("boom", strict_err.getvalue())

    def test_list_sections_text_and_json_formats(self) -> None:
        expected_ids = list(create_default_registry().section_ids())
        text_out = io.StringIO()
        self.assertEqual(main(["list-sections"], stream=text_out, err_stream=io.StringIO()), 0)
        lines = text_out.getvalue().strip().splitlines()
        self.assertEqual(len(lines), len(expected_ids))
        self.assertTrue(lines[0].startswith("overview\toverview\tin_ci\t"))

        json_out = io.StringIO()
        self.assertEqual(
            main(["list-sections", "--json"], stream=json_out, err_stream=io.StringIO()), 0
        )
        parsed = json.loads(json_out.getvalue())
        parsed_ids = [item["id"] for item in parsed]
        self.assertEqual(parsed_ids, expected_ids)
        self.assertTrue(
            {"overview", "active_model", "models", "pipeline_health", "code_quality", "code_review", "ops_harness"}.issubset(
                parsed_ids
            )
        )

    def test_merge_history_subcommand_syncs_and_reports_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = root / "src", root / "dst"
            (src / "snapshots" / "overview").mkdir(parents=True)
            (src / "snapshots" / "overview" / "history.jsonl").write_text(
                '{"metrics":{"n":1},"pointId":"p1","timestamp":"2026-12-08T03:00:00Z"}\n',
                encoding="utf-8",
            )
            out, err = io.StringIO(), io.StringIO()
            code = main(["merge-history", "--src", str(src), "--dst", str(dst)], stream=out, err_stream=err)
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn("Synced 1 file(s)", out.getvalue())
            self.assertTrue((dst / "snapshots" / "overview" / "history.jsonl").is_file())

            bad_err = io.StringIO()
            bad_code = main(
                ["merge-history", "--src", str(root / "nope"), "--dst", str(dst)],
                stream=io.StringIO(),
                err_stream=bad_err,
            )
            self.assertEqual(bad_code, 1)
            self.assertIn("Error:", bad_err.getvalue())

    def test_import_external_subcommand_imports_url_and_file_and_reports_errors(self) -> None:
        snap = SectionSnapshot(
            section_id="active_model",
            category=SectionCategory.FORECASTING,
            title="Active Forecaster",
            generated_at=_T0,
            status=SectionStatus.OK,
            summary="Active: persistence@1",
            payload={"schemaVersion": 1},
            history=(HistoryPoint("2026-12-08-active_model", _T0, {"coverage30dPct": 99.9}),),
            freshness_max_age_seconds=129600,
        )
        raw = json.dumps(snap.to_dict())
        url = "http://127.0.0.1:8080/api/snapshots/active_model"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hist_dir = root / "history"
            out, err = io.StringIO(), io.StringIO()
            code = main(
                ["import-external", "--section", "active_model", "--url", url, "--history-dir", str(hist_dir)],
                clock=FakeClock(_T1),
                http_fetcher=FakeHttpFetcher({url: raw}),
                stream=out,
                err_stream=err,
            )
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn("Imported active_model", out.getvalue())
            self.assertTrue((hist_dir / "snapshots" / "active_model" / "latest.json").is_file())
            self.assertTrue((hist_dir / "snapshots" / "active_model" / "history.jsonl").is_file())

            snap_file = root / "snap.json"
            snap_file.write_text(raw, encoding="utf-8")
            out2, err2 = io.StringIO(), io.StringIO()
            code2 = main(
                ["import-external", "--section", "active_model", "--file", str(snap_file), "--history-dir", str(hist_dir)],
                clock=FakeClock(_T1),
                stream=out2,
                err_stream=err2,
            )
            self.assertEqual(code2, 0, err2.getvalue())
            self.assertIn("0 added, 1 skipped", out2.getvalue())

            bad_err = io.StringIO()
            bad_code = main(
                [
                    "import-external", "--section", "active_model",
                    "--url", "http://example.com/api/snapshots/active_model",
                    "--history-dir", str(hist_dir),
                ],
                clock=FakeClock(_T1),
                http_fetcher=FakeHttpFetcher({}),
                stream=io.StringIO(),
                err_stream=bad_err,
            )
            self.assertEqual(bad_code, 1)
            self.assertIn("Error:", bad_err.getvalue())

    def test_build_with_write_history_dir_isolates_written_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            read_dir, write_dir, out_dir = root / "read", root / "write", root / "dist"
            read_store = FileSystemHistoryStore(read_dir)
            read_store.save_latest(
                SectionSnapshot(
                    section_id="pipeline_health",
                    category=SectionCategory.PIPELINE,
                    title="Data Pipeline Health",
                    generated_at=_T0,
                    status=SectionStatus.OK,
                    summary="seeded pipeline",
                    payload={"ok": True},
                )
            )
            cache_file = read_dir / "snapshots" / "code_review" / "cache.json"
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text('{"entries":{}}\n', encoding="utf-8")
            reg = CollectorRegistry((
                OverviewCollector(),
                ExternalSnapshotCollector(
                    "pipeline_health", SectionCategory.PIPELINE, "Data Pipeline Health", "Pipeline metrics.",
                ),
            ))
            out, err = io.StringIO(), io.StringIO()
            code = main(
                [
                    "build",
                    "--repo-dir", str(root),
                    "--out-dir", str(out_dir),
                    "--history-dir", str(read_dir),
                    "--write-history-dir", str(write_dir),
                ],
                clock=FakeClock(_T1),
                git_reader=FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
                registry=reg,
                stream=out,
                err_stream=err,
            )
            self.assertEqual(code, 0, err.getvalue())
            self.assertTrue((write_dir / "meta.json").is_file())
            self.assertTrue((write_dir / "snapshots" / "overview" / "latest.json").is_file())
            self.assertFalse((write_dir / "snapshots" / "pipeline_health").exists())
            self.assertFalse((write_dir / "snapshots" / "code_review").exists())
            built_ext = json.loads((out_dir / "data" / "sections" / "pipeline_health.json").read_text(encoding="utf-8"))
            self.assertEqual(built_ext["summary"], "seeded pipeline")


if __name__ == "__main__":
    unittest.main()
