"""Boundary unit tests for `AgyJudgeRunner`, `FallbackJudgeRunner`, and `AgyQuotaReader`."""
from __future__ import annotations

import json
import subprocess
import unittest

from code_review.boundaries import AgyJudgeRunner, AgyQuotaReader, FallbackJudgeRunner, JudgeResult, is_quota_error
from code_review.models import DEFAULT_MODEL_CHAIN
from code_review.telemetry import TokenUsage
from code_review.tests.fakes import FakeCommandRunner, FakeJudgeRunner

_SAMPLE_USAGE_ENVELOPE = json.dumps({
    "status": "SUCCESS",
    "command": {
        "name": "usage",
        "data": {
            "groups": [
                {"name": "Gemini Models", "buckets": [
                    {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 0.635},
                    {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.859},
                ]},
                {"name": "Claude and GPT models", "buckets": [
                    {"id": "3p-weekly", "window": "weekly", "remaining_fraction": 0.91},
                    {"id": "3p-5h", "window": "5h", "remaining_fraction": 0.20},
                ]},
            ]
        },
    },
})


def _proc(stdout: str = "", stderr: str = "", rc: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=("agy",), returncode=rc, stdout=stdout, stderr=stderr)

class BoundariesTest(unittest.TestCase):
    def test_agy_judge_parses_structured_output_and_enforces_isolated_flags(self) -> None:
        env = json.dumps({
            "status": "SUCCESS",
            "structured_output": {"d3_test_discipline": {"findings": [], "level": 4}},
            "usage": {"input_tokens": 1200, "output_tokens": 250, "cache_read_tokens": 100},
        })
        cmd = FakeCommandRunner([_proc(stdout=env)])
        res = AgyJudgeRunner(cmd, timeout_s=90).evaluate("PROMPT", {"type": "object"}, model="claude-opus-5-5-medium")
        self.assertTrue(res.ok)
        self.assertEqual(res.model_id, "claude-opus-5-5-medium")
        self.assertEqual(res.usage, TokenUsage(1200, 250, 100))
        self.assertEqual(res.payload, {"d3_test_discipline": {"findings": [], "level": 4}})
        argv, _cwd = cmd.calls[0]
        self.assertIn("--json-schema", argv)
        self.assertIn("--disable-slash-commands", argv)
        self.assertNotIn("--dangerously-skip-permissions", argv)

    def test_agy_judge_handles_response_fallback_timeout_missing_and_quota(self) -> None:
        fenced = json.dumps({"status": "SUCCESS", "response": '```json\n{"k": 1}\n```'})
        quota_err = json.dumps({"status": "ERROR", "error": "Quota exceeded"})
        cmd = FakeCommandRunner([
            _proc(stdout=fenced),
            _proc(stdout=quota_err, stderr="RESOURCE_EXHAUSTED", rc=1),
            subprocess.TimeoutExpired(cmd="agy", timeout=10),
            FileNotFoundError("agy"),
        ])
        judge = AgyJudgeRunner(cmd)
        self.assertEqual(judge.evaluate("p", {}).payload, {"k": 1})
        q_res = judge.evaluate("p", {}, model="claude-opus-5-5-medium")
        self.assertFalse(q_res.ok)
        self.assertTrue(is_quota_error(q_res))
        self.assertEqual(judge.evaluate("p", {}).error, "timed out")
        self.assertEqual(judge.evaluate("p", {}).error, "agy not found")

    def test_fallback_judge_follows_opus_sonnet_gemini_chain_and_stops_on_non_quota(self) -> None:
        inner = FakeJudgeRunner(results=[
            JudgeResult(False, "claude-opus-5-5-medium", error="quota exhausted"),
            JudgeResult(True, "claude-sonnet-5-5-medium", payload={"ok": True}),
            JudgeResult(False, "claude-sonnet-5-5-medium", error="quota exhausted"),
            JudgeResult(True, "gemini-4-neon-medium", payload={"ok": True}),
            JudgeResult(False, "gemini-4-neon-medium", error="schema syntax error"),
        ])
        fb = FallbackJudgeRunner(inner, DEFAULT_MODEL_CHAIN)
        self.assertEqual(fb.primary_model_id, "claude-opus-5-5-medium")
        r1 = fb.evaluate("p1", {})
        self.assertTrue(r1.ok)
        self.assertEqual(r1.model_id, "claude-sonnet-5-5-medium")
        r2 = fb.evaluate("p2", {})
        self.assertTrue(r2.ok)
        self.assertEqual(r2.model_id, "gemini-4-neon-medium")
        r3 = fb.evaluate("p3", {})
        self.assertFalse(r3.ok)
        self.assertEqual(r3.error, "schema syntax error")

    def test_agy_quota_reader_parses_live_json_and_handles_failures(self) -> None:
        cmd = FakeCommandRunner([_proc(stdout=_SAMPLE_USAGE_ENVELOPE), _proc(stdout="bad", rc=1), FileNotFoundError()])
        reader = AgyQuotaReader(cmd)
        usage = reader.read_quota()
        self.assertIsNotNone(usage)
        assert usage is not None
        self.assertEqual(usage.claude_weekly_used_pct, 9.0)
        self.assertEqual(usage.claude_five_hour_used_pct, 80.0)
        self.assertEqual(usage.gemini_weekly_used_pct, 36.5)
        self.assertTrue(usage.exceeds_claude_limit(75.0))
        self.assertIsNone(reader.read_quota())
        self.assertIsNone(reader.read_quota())

if __name__ == "__main__":
    unittest.main()
