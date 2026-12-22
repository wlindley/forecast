from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecast_common import TokenUsage
from forecast_common.testing import FakeClock
from status_page.boundaries.ops import (
    AgentRunRecord,
    CodeReviewSpendRecord,
    DeployReleaseSnapshot,
    LiveOpsDataReader,
    OpsQuotaSnapshot,
    WorkflowRunRecord,
    parse_ops_quota_json,
)
from status_page.cli import main as cli_main
from status_page.history_store import FileSystemHistoryStore
from status_page.models import SectionSnapshot, SectionStatus
from status_page.ops_harness import CORE_WORKFLOWS, build_ops_harness_snapshot
from status_page.tests.fakes import FakeOpsDataReader, RoutingRunCmd

_NOW = datetime(2026, 12, 12, 21, 0, 0, tzinfo=timezone.utc)
_SECRET_OUTPUT = "RAW_AGENT_OUTPUT_SECRET_DO_NOT_LEAK"
_SECRET_ERROR = "RAW_STACKTRACE_TOKEN_12345"


def _sample_reader() -> FakeOpsDataReader:
    runs = (
        AgentRunRecord(
            _NOW - timedelta(days=2), "issue", 119, None, True, None, 120.0,
            TokenUsage(input_tokens=500_000, output_tokens=100_000, cache_read_tokens=100_000),
        ),
        AgentRunRecord(
            _NOW - timedelta(days=1), "pr", 122, "claude-opus-5-5-medium", False, None, 240.0,
            TokenUsage(input_tokens=200_000, output_tokens=50_000, cache_read_tokens=0),
        ),
        AgentRunRecord(
            _NOW - timedelta(hours=4), "shepherd", 122, None, True, "merged", 8.0,
            TokenUsage(),
        ),
        AgentRunRecord(
            _NOW - timedelta(days=20), "issue", 101, "claude-sonnet-5-5-medium", True, None, 90.0,
            TokenUsage(input_tokens=100_000, output_tokens=20_000, cache_read_tokens=0),
        ),
    )
    cr_spend = (
        CodeReviewSpendRecord(
            _NOW - timedelta(days=1), "claude-opus-5-5-medium",
            TokenUsage(input_tokens=100_000, output_tokens=20_000), 3.0,
        ),
    )
    deploy_runs = (
        WorkflowRunRecord(
            901, "deploy.yml", "completed", "success",
            _NOW - timedelta(hours=3), _NOW - timedelta(hours=3) + timedelta(seconds=95),
            95, "push", "https://github.com/wlindley/forecast/actions/runs/901",
        ),
        WorkflowRunRecord(
            900, "deploy.yml", "completed", "failure",
            _NOW - timedelta(days=2), _NOW - timedelta(days=2) + timedelta(seconds=60),
            60, "push", "https://github.com/wlindley/forecast/actions/runs/900",
        ),
    )
    tests_runs = (
        WorkflowRunRecord(
            910, "tests.yml", "completed", "success",
            _NOW - timedelta(hours=1), _NOW - timedelta(hours=1) + timedelta(seconds=140),
            140, "pull_request", "https://github.com/wlindley/forecast/actions/runs/910",
        ),
    )
    return FakeOpsDataReader(
        agent_runs=runs,
        code_review_spend=cr_spend,
        quota=OpsQuotaSnapshot(22.5, 8.0, 11.0, 2.5),
        release=DeployReleaseSnapshot("20261212T180000Z-abcdef012345", "abcdef0123456789", "2026-12-12T18:00:00Z", 11),
        workflow_runs={"deploy.yml": deploy_runs, "tests.yml": tests_runs},
    )


class OpsHarnessAggregationTest(unittest.TestCase):
    def test_empty_reader_returns_pending_snapshot(self) -> None:
        snap = build_ops_harness_snapshot(FakeOpsDataReader(), FakeClock(_NOW))
        self.assertEqual(snap.section_id, "ops_harness")
        self.assertEqual(snap.status, SectionStatus.PENDING)
        self.assertEqual(snap.payload["healthStatus"], "pending")
        self.assertEqual(snap.payload["alerts"], ())
        self.assertEqual(snap.history, ())
        self.assertEqual(len(snap.payload["workflowHealth"]), len(CORE_WORKFLOWS))

    def test_aggregates_throughput_spend_quota_deploy_and_workflows(self) -> None:
        snap = build_ops_harness_snapshot(_sample_reader(), FakeClock(_NOW))
        self.assertEqual(snap.status, SectionStatus.OK)
        self.assertEqual(snap.payload["healthStatus"], "ok")
        self.assertEqual(snap.payload["alerts"], ())
        self.assertEqual(len(snap.history), 1)
        roundtrip = SectionSnapshot.from_dict(snap.to_dict())
        self.assertEqual(roundtrip.section_id, "ops_harness")

        w7 = snap.payload["agentThroughput"]["windows"]["7d"]
        self.assertEqual(w7["totalRuns"], 3)
        self.assertEqual(w7["okRuns"], 2)
        self.assertEqual(w7["errorRuns"], 1)
        self.assertEqual(w7["byKind"], {"issue": 1, "pr": 1, "shepherd": 1})
        self.assertEqual(w7["llmRuns"], 2)
        self.assertEqual(w7["fallbackRuns"], 1)
        self.assertEqual(w7["fallbackRatePct"], 50.0)
        self.assertEqual(w7["medianDurationSeconds"], 120.0)

        w30 = snap.payload["agentThroughput"]["windows"]["30d"]
        self.assertEqual(w30["totalRuns"], 4)
        self.assertEqual(len(snap.payload["agentThroughput"]["dailyTrend30d"]), 30)

        spend_7d = snap.payload["spendAndQuota"]["windows"]["7d"]
        self.assertGreater(spend_7d["estimatedUsd"], 3.0)
        self.assertEqual(spend_7d["byWorkload"]["code_review"]["estimatedUsd"], 3.0)
        self.assertEqual(spend_7d["byWorkload"]["shepherd"]["runs"], 0)
        self.assertEqual(snap.payload["spendAndQuota"]["quota"]["claudeWeeklyUsedPct"], 22.5)

        deploy = snap.payload["autoDeploy"]
        self.assertTrue(deploy["release"]["available"])
        self.assertEqual(deploy["release"]["shortSha"], "abcdef0")
        self.assertEqual(deploy["passRate30dPct"], 50.0)
        self.assertEqual(deploy["failureCount30d"], 1)

    def _wf_run(self, workflow_file: str, conclusion: str) -> WorkflowRunRecord:
        return WorkflowRunRecord(
            999, workflow_file, "completed", conclusion,
            _NOW - timedelta(minutes=10), _NOW - timedelta(minutes=9), 60,
            "push", "https://github.com/wlindley/forecast/actions/runs/999",
        )

    def test_escalates_latest_workflow_or_deploy_failure_to_error(self) -> None:
        for wf_file, conclusion in (("status-page.yml", "failure"), ("deploy.yml", "timed_out")):
            reader = FakeOpsDataReader(
                quota=OpsQuotaSnapshot(20.0, 10.0, 5.0, 1.0),
                workflow_runs={wf_file: (self._wf_run(wf_file, conclusion),)},
            )
            snap = build_ops_harness_snapshot(reader, FakeClock(_NOW))
            self.assertEqual(snap.status, SectionStatus.ERROR)
            self.assertEqual(snap.payload["healthStatus"], "error")
            self.assertEqual(snap.payload["alerts"], (f"workflow_failure:{wf_file}",))
            self.assertEqual(snap.to_dict()["payload"]["alerts"], [f"workflow_failure:{wf_file}"])
            self.assertIn(wf_file, snap.summary)

    def test_escalates_claude_weekly_or_5h_quota_warning_to_stale(self) -> None:
        passing = {"deploy.yml": (self._wf_run("deploy.yml", "success"),)}
        weekly = build_ops_harness_snapshot(
            FakeOpsDataReader(quota=OpsQuotaSnapshot(75.0, 12.0, 10.0, 5.0), workflow_runs=passing),
            FakeClock(_NOW),
        )
        self.assertEqual(weekly.status, SectionStatus.STALE)
        self.assertEqual(weekly.payload["healthStatus"], "warn")
        self.assertEqual(weekly.payload["alerts"], ("claude_weekly_quota_high",))
        five_hour = build_ops_harness_snapshot(
            FakeOpsDataReader(quota=OpsQuotaSnapshot(40.0, 78.4, 10.0, 5.0), workflow_runs=passing),
            FakeClock(_NOW),
        )
        self.assertEqual(five_hour.status, SectionStatus.STALE)
        self.assertEqual(five_hour.payload["healthStatus"], "warn")
        self.assertEqual(five_hour.payload["alerts"], ("claude_5h_quota_high",))

    def test_workflow_failure_takes_priority_over_claude_quota_warning(self) -> None:
        reader = FakeOpsDataReader(
            quota=OpsQuotaSnapshot(82.0, 76.5, 10.0, 5.0),
            workflow_runs={"deploy.yml": (self._wf_run("deploy.yml", "failure"),)},
        )
        snap = build_ops_harness_snapshot(reader, FakeClock(_NOW))
        self.assertEqual(snap.status, SectionStatus.ERROR)
        self.assertEqual(snap.payload["healthStatus"], "error")
        self.assertEqual(
            snap.payload["alerts"],
            ("workflow_failure:deploy.yml", "claude_weekly_quota_high", "claude_5h_quota_high"),
        )


class LiveOpsDataReaderAndCliTest(unittest.TestCase):
    def test_live_reader_parses_files_and_strips_raw_output_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "agent-runs"
            log_dir.mkdir()
            (log_dir / "20261212T200000Z-issue-119.json").write_text(json.dumps({
                "timestamp": "2026-12-12T20:00:00+00:00", "kind": "issue", "number": 119,
                "model": "claude-opus-5-5-medium", "ok": False, "error": _SECRET_ERROR,
                "duration_s": 42.5, "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_tokens": 50},
                "output": _SECRET_OUTPUT,
            }), encoding="utf-8")
            (log_dir / "corrupt.json").write_text("{broken", encoding="utf-8")
            cr_cache = root / "cache.json"
            cr_cache.write_text(json.dumps({
                "spend": [{
                    "timestamp": "2026-12-12T10:00:00Z", "modelId": "claude-sonnet-5-5",
                    "inputTokens": 5000, "outputTokens": 1000, "estimatedUsd": 0.03,
                }]
            }), encoding="utf-8")
            rel_path = root / "release.json"
            rel_path.write_text(json.dumps({
                "release_id": "20261212T180000Z-123456789abc", "sha": "123456789abcdef",
                "deployed_at_utc": "2026-12-12T18:00:00Z", "units": ["a.service", "b.timer"],
            }), encoding="utf-8")
            quota_env = json.dumps({
                "status": "SUCCESS",
                "command": {"data": {"groups": [
                    {"name": "Claude", "buckets": [{"window": "weekly", "remaining_fraction": 0.75}, {"window": "5h", "remaining_fraction": 0.9}]},
                    {"name": "Gemini", "buckets": [{"window": "weekly", "remaining_fraction": 0.8}, {"window": "5h", "remaining_fraction": 1.0}]},
                ]}},
            })
            gh_runs = json.dumps({"workflow_runs": [{
                "id": 77, "status": "completed", "conclusion": "success",
                "created_at": "2026-12-12T19:00:00Z", "run_started_at": "2026-12-12T19:00:05Z",
                "updated_at": "2026-12-12T19:01:05Z", "event": "push",
                "html_url": "https://github.com/wlindley/forecast/actions/runs/77",
            }]})
            runner = RoutingRunCmd({
                "agy usage": subprocess.CompletedProcess(("agy",), 0, quota_env, ""),
                "deploy.yml": subprocess.CompletedProcess(("gh",), 0, gh_runs, ""),
            })
            reader = LiveOpsDataReader(
                agent_log_dir=log_dir, code_review_cache_path=cr_cache,
                release_json_path=rel_path, run_cmd=runner,
            )
            snap = build_ops_harness_snapshot(reader, FakeClock(_NOW))
            raw_json = json.dumps(snap.to_dict())
            self.assertNotIn(_SECRET_OUTPUT, raw_json)
            self.assertNotIn(_SECRET_ERROR, raw_json)
            self.assertEqual(snap.payload["spendAndQuota"]["quota"]["claudeWeeklyUsedPct"], 25.0)
            self.assertEqual(snap.payload["autoDeploy"]["release"]["unitCount"], 2)
            self.assertEqual(snap.payload["autoDeploy"]["recentDeploys"][0]["durationSeconds"], 60)

    def test_parse_quota_rejects_malformed_and_cli_collects_snapshot(self) -> None:
        self.assertIsNone(parse_ops_quota_json(""))
        self.assertIsNone(parse_ops_quota_json("not json"))
        self.assertIsNone(parse_ops_quota_json(json.dumps({"status": "ERROR"})))
        with tempfile.TemporaryDirectory() as tmp:
            hist_dir = Path(tmp) / "history"
            out_file = Path(tmp) / "ops.json"
            out, err = io.StringIO(), io.StringIO()
            rc = cli_main(
                ["collect-ops-harness", "--history-dir", str(hist_dir), "--out-file", str(out_file)],
                clock=FakeClock(_NOW), ops_reader=_sample_reader(), stream=out, err_stream=err,
            )
            self.assertEqual(rc, 0, err.getvalue())
            store = FileSystemHistoryStore(hist_dir)
            loaded = store.load_latest("ops_harness")
            self.assertIsNotNone(loaded)
            self.assertEqual(len(store.load_history("ops_harness")), 1)
            self.assertTrue(out_file.is_file())


if __name__ == "__main__":
    unittest.main()
