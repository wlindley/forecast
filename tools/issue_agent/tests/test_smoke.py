import unittest

from issue_agent.agy_runner import RunResult
from issue_agent.model_policy import ModelChains
from issue_agent.smoke import PROMPT, Outcome, check

CHAINS = ModelChains.parse('{"heavy": [null, "opus"], "light": [null, "sonnet"]}')
OK = RunResult(True, "", {"total_tokens": 7})
QUOTA = RunResult(False, "Individual quota reached.")
BAD_SLUG = RunResult(False, "unknown model")


class FakeRunner:
    """Hand-written AgentRunner fake: canned result per model, records calls."""

    def __init__(self, results):
        self.results, self.calls = results, []

    def run(self, prompt, cwd, model=None):
        self.calls.append((prompt, cwd, model))
        return self.results[model]


class SmokeTest(unittest.TestCase):
    def test_runs_each_distinct_model_once_with_smoke_prompt(self):
        runner = FakeRunner({None: OK, "opus": OK, "sonnet": OK})
        check(runner, CHAINS, "/w")
        self.assertEqual(runner.calls, [(PROMPT, "/w", m) for m in (None, "opus", "sonnet")])

    def test_all_ok_passes(self):
        report = check(FakeRunner({None: OK, "opus": OK, "sonnet": OK}), CHAINS, "/w")
        self.assertTrue(report.passed)

    def test_default_out_of_quota_with_claude_ok_passes(self):
        report = check(FakeRunner({None: QUOTA, "opus": OK, "sonnet": OK}), CHAINS, "/w")
        self.assertEqual(report.outcomes[None], Outcome.QUOTA)
        self.assertTrue(report.passed)

    def test_non_quota_error_fails_even_if_tier_has_ok(self):
        report = check(FakeRunner({None: OK, "opus": BAD_SLUG, "sonnet": OK}), CHAINS, "/w")
        self.assertEqual(report.outcomes["opus"], Outcome.ERROR)
        self.assertFalse(report.passed)

    def test_tier_with_no_working_model_fails(self):
        report = check(FakeRunner({None: QUOTA, "opus": QUOTA, "sonnet": OK}), CHAINS, "/w")
        self.assertFalse(report.passed)

    def test_lines_name_default_and_show_outcome_tokens_and_error(self):
        report = check(FakeRunner({None: QUOTA, "opus": OK, "sonnet": BAD_SLUG}), CHAINS, "/w")
        self.assertEqual(report.lines(), [
            "(default): quota - Individual quota reached.",
            "opus: ok - 7 tokens",
            "sonnet: error - unknown model",
            "tier heavy: ok", "tier light: FAILED", "smoke: FAILED"])


if __name__ == "__main__":
    unittest.main()
