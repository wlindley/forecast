import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from issue_agent.agy_runner import RunResult
from issue_agent.model_policy import FallbackRunner, ModelChains, is_quota_error

QUOTA_ERROR = ("Individual quota reached. Please upgrade your subscription to increase "
               "your limits. Resets in 122h25m5s.")


class ModelChainsTest(unittest.TestCase):
    def test_parses_tiers_with_null_as_default(self):
        chains = ModelChains.parse('{"heavy": [null, "opus"], "light": [null, "sonnet"]}')
        self.assertEqual((chains.heavy, chains.light), ((None, "opus"), (None, "sonnet")))

    def test_models_lists_each_distinct_model_once_in_order(self):
        chains = ModelChains.parse('{"heavy": [null, "opus"], "light": [null, "sonnet"]}')
        self.assertEqual(chains.models, (None, "opus", "sonnet"))

    def test_missing_tier_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "light"):
            ModelChains.parse('{"heavy": [null]}')

    def test_empty_chain_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "heavy"):
            ModelChains.parse('{"heavy": [], "light": [null]}')

    def test_non_string_slug_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "slug"):
            ModelChains.parse('{"heavy": [3], "light": [null]}')

    def test_non_list_chain_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "light"):
            ModelChains.parse('{"heavy": [null], "light": "opus"}')

    def test_committed_models_json_is_valid(self):
        path = Path(__file__).resolve().parents[1] / "models.json"
        chains = ModelChains.parse(path.read_text())
        self.assertEqual(chains.heavy[0], None)
        self.assertEqual(chains.light[0], None)


class QuotaClassifierTest(unittest.TestCase):
    def test_captured_quota_message_is_quota(self):
        self.assertTrue(is_quota_error(RunResult(False, QUOTA_ERROR)))

    def test_resource_exhausted_in_output_is_quota(self):
        result = RunResult(False, "exit 1, status ERROR", {}, 'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED"}')
        self.assertTrue(is_quota_error(result))

    def test_unknown_model_is_not_quota(self):
        self.assertFalse(is_quota_error(RunResult(False, "unknown model: claude-x")))

    def test_auth_error_is_not_quota(self):
        self.assertFalse(is_quota_error(RunResult(False, "authentication required")))

    def test_timeout_is_not_quota(self):
        self.assertFalse(is_quota_error(RunResult(False, "timed out")))

    def test_success_is_not_quota(self):
        self.assertFalse(is_quota_error(RunResult(True, "", {}, "quota fine")))


class FakeRunner:
    def __init__(self, outcomes):
        self._outcomes, self.calls = outcomes, []

    def run(self, prompt, cwd, model=None):
        self.calls.append((prompt, cwd, model))
        return self._outcomes[model]


class FallbackRunnerTest(unittest.TestCase):
    def test_first_model_succeeds_stops_after_one_call(self):
        inner = FakeRunner({None: RunResult(True, "", {"total_tokens": 3})})
        result = FallbackRunner(inner, (None, "opus")).run("p", "/w")
        self.assertEqual((result.ok, result.model), (True, None))
        self.assertEqual(inner.calls, [("p", "/w", None)])

    def test_quota_error_falls_back_to_next_model(self):
        inner = FakeRunner({None: RunResult(False, QUOTA_ERROR), "opus": RunResult(True)})
        result = FallbackRunner(inner, (None, "opus")).run("p", "/w")
        self.assertEqual((result.ok, result.model), (True, "opus"))
        self.assertEqual(inner.calls, [("p", "/w", None), ("p", "/w", "opus")])

    def test_non_quota_error_does_not_fall_back(self):
        inner = FakeRunner({None: RunResult(False, "timed out"), "opus": RunResult(True)})
        result = FallbackRunner(inner, (None, "opus")).run("p", "/w")
        self.assertEqual((result.ok, result.error), (False, "timed out"))
        self.assertEqual(inner.calls, [("p", "/w", None)])

    def test_all_models_out_of_quota_reports_exhausted(self):
        inner = FakeRunner({None: RunResult(False, QUOTA_ERROR), "opus": RunResult(False, QUOTA_ERROR)})
        result = FallbackRunner(inner, (None, "opus")).run("p", "/w")
        self.assertEqual((result.ok, result.error), (False, "all models out of quota"))

    def test_exhausted_model_is_skipped_on_later_calls(self):
        inner = FakeRunner({None: RunResult(False, QUOTA_ERROR), "opus": RunResult(True)})
        fb = FallbackRunner(inner, (None, "opus"))
        fb.run("p1", "/w")
        fb.run("p2", "/w")
        self.assertEqual(inner.calls, [("p1", "/w", None), ("p1", "/w", "opus"), ("p2", "/w", "opus")])

    def test_concurrent_runs_execute_in_parallel_and_share_exhaustion(self):
        barrier = threading.Barrier(2, timeout=2.0)
        lock = threading.Lock()
        calls = []

        class ConcurrentRunner:
            def run(self, prompt, cwd, model=None):
                with lock:
                    calls.append((prompt, model))
                if model is None:
                    barrier.wait()
                    return RunResult(False, QUOTA_ERROR)
                return RunResult(True)

        fb = FallbackRunner(ConcurrentRunner(), (None, "opus"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            r1 = pool.submit(fb.run, "p1", "/w1")
            r2 = pool.submit(fb.run, "p2", "/w2")
            self.assertEqual((r1.result().model, r2.result().model), ("opus", "opus"))
        # Subsequent call skips None immediately (no barrier hit).
        r3 = fb.run("p3", "/w3")
        self.assertEqual((r3.ok, r3.model), (True, "opus"))
        self.assertEqual([m for p, m in calls if p == "p3"], ["opus"])


if __name__ == "__main__":
    unittest.main()
