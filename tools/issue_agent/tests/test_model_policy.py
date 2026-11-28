import unittest
from pathlib import Path

from issue_agent.agy_runner import RunResult
from issue_agent.model_policy import ModelChains, is_quota_error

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


if __name__ == "__main__":
    unittest.main()
