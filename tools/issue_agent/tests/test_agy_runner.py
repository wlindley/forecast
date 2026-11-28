import json
import subprocess
import unittest

from issue_agent.agy_runner import AgyRunner, RunResult


class FakeExec:
    """Hand-written fake of the subprocess boundary: records argv, replays one outcome."""

    def __init__(self, stdout="", stderr="", returncode=0, raises=None):
        self.calls = []
        self._done = subprocess.CompletedProcess([], returncode, stdout, stderr)
        self._raises = raises

    def __call__(self, argv, cwd, timeout):
        self.calls.append((argv, cwd, timeout))
        if self._raises:
            raise self._raises
        return self._done


def envelope(status, error="", usage=None):
    return json.dumps({"status": status, "error": error, "usage": usage or {}})


class AgyRunnerTest(unittest.TestCase):
    def test_success_envelope_is_ok_with_usage(self):
        fake = FakeExec(envelope("SUCCESS", usage={"total_tokens": 5}))
        result = AgyRunner(fake).run("hi", "/w")
        self.assertEqual((result.ok, result.usage), (True, {"total_tokens": 5}))

    def test_default_model_passes_no_model_flag(self):
        fake = FakeExec(envelope("SUCCESS"))
        AgyRunner(fake, timeout_s=60).run("hi", "/w")
        argv, cwd, timeout = fake.calls[0]
        self.assertEqual(argv, ["agy", "-p", "hi", "--output-format", "json",
                                "--dangerously-skip-permissions", "--print-timeout", "60s"])
        self.assertEqual((cwd, timeout), ("/w", 90))

    def test_named_model_adds_model_flag(self):
        fake = FakeExec(envelope("SUCCESS"))
        AgyRunner(fake).run("hi", "/w", model="claude-opus-5-5-medium")
        self.assertEqual(fake.calls[0][0][-2:], ["--model", "claude-opus-5-5-medium"])

    def test_error_envelope_is_not_ok_with_error_and_stderr(self):
        fake = FakeExec(envelope("ERROR", "Individual quota reached."),
                        stderr="AGY_ERROR: RESOURCE_EXHAUSTED", returncode=1)
        result = AgyRunner(fake).run("hi", "/w")
        self.assertEqual((result.ok, result.error), (False, "Individual quota reached."))
        self.assertIn("RESOURCE_EXHAUSTED", result.output)

    def test_non_json_stdout_is_not_ok(self):
        result = AgyRunner(FakeExec("boom", returncode=2)).run("hi", "/w")
        self.assertFalse(result.ok)
        self.assertIn("exit 2", result.error)

    def test_success_envelope_with_nonzero_exit_is_not_ok(self):
        result = AgyRunner(FakeExec(envelope("SUCCESS"), returncode=1)).run("hi", "/w")
        self.assertFalse(result.ok)

    def test_timeout_is_not_ok(self):
        fake = FakeExec(raises=subprocess.TimeoutExpired(["agy"], 90))
        result = AgyRunner(fake).run("hi", "/w")
        self.assertEqual((result.ok, result.error), (False, "timed out"))

    def test_missing_binary_is_not_ok(self):
        result = AgyRunner(FakeExec(raises=FileNotFoundError("agy"))).run("hi", "/w")
        self.assertEqual((result.ok, result.error), (False, "agy not found"))


class RunResultTest(unittest.TestCase):
    def test_defaults_are_empty(self):
        self.assertEqual(RunResult(True), RunResult(True, "", {}, ""))


if __name__ == "__main__":
    unittest.main()
