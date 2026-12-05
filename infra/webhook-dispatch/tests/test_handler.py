"""Boundary tests for handler.py (HTTP guards, dispatch wiring, Settings.from_env)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import unittest

from handler import MAX_BODY_BYTES, Settings, handle
from webhook import WebhookConfig

SECRET = "test-webhook-secret"
CONFIG = WebhookConfig(repo="wlindley/forecast", owner="wlindley", webhook_secret=SECRET)
VALID_ENV = {
    "REPO": "wlindley/forecast", "OWNER": "wlindley", "WORKFLOW": "issue-agent.yml",
    "REF": "main", "APP_ID": "6053044", "INSTALLATION_ID": "188885366",
    "WEBHOOK_SECRET": SECRET, "APP_PRIVATE_KEY": "-----BEGIN PRIVATE KEY-----\nfake",
}


def sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


def review_body(text: str = "Please split this function.") -> bytes:
    return json.dumps({
        "action": "submitted", "repository": {"full_name": "wlindley/forecast"},
        "sender": {"login": "wlindley"}, "review": {"body": text},
    }).encode()


class FakeDispatcher:
    def __init__(self, error: Exception | None = None):
        self.calls = 0
        self._error = error

    def dispatch(self) -> None:
        self.calls += 1
        if self._error is not None:
            raise self._error


class HandlerTest(unittest.TestCase):
    def test_rejects_non_post_with_405(self):
        disp = FakeDispatcher()
        status, _ = handle("GET", "ping", "", b"", CONFIG, disp)
        self.assertEqual((status, disp.calls), (405, 0))

    def test_rejects_oversized_body_with_413(self):
        disp = FakeDispatcher()
        body = b"x" * (MAX_BODY_BYTES + 1)
        status, _ = handle("POST", "pull_request_review", sign(body), body, CONFIG, disp)
        self.assertEqual((status, disp.calls), (413, 0))

    def test_ping_and_ignored_events_never_call_dispatcher(self):
        disp = FakeDispatcher()
        ping = b'{"zen":"ok"}'
        self.assertEqual(handle("POST", "ping", sign(ping), ping, CONFIG, disp), (200, "pong"))
        bare = review_body("")
        status, _ = handle("POST", "pull_request_review", sign(bare), bare, CONFIG, disp)
        self.assertEqual(status, 200)
        bad_sig_status, _ = handle("POST", "pull_request_review", "sha256=bad", bare, CONFIG, disp)
        self.assertEqual((bad_sig_status, disp.calls), (401, 0))

    def test_actionable_event_calls_dispatcher_and_returns_202(self):
        disp = FakeDispatcher()
        body = review_body("Check edge case.")
        with self.assertLogs("webhook_dispatch", level=logging.INFO) as logs:
            res = handle("POST", "pull_request_review", sign(body), body, CONFIG, disp)
        self.assertEqual((res, disp.calls), ((202, "dispatched"), 1))
        self.assertNotIn("Check edge case", "\n".join(logs.output))

    def test_dispatcher_error_returns_502(self):
        disp = FakeDispatcher(RuntimeError("GitHub HTTP 500"))
        body = review_body("Fix me.")
        with self.assertLogs("webhook_dispatch", level=logging.ERROR):
            status, _ = handle("POST", "pull_request_review", sign(body), body, CONFIG, disp)
        self.assertEqual((status, disp.calls), (502, 1))

    def test_settings_from_env_valid_and_invalid(self):
        s = Settings.from_env(VALID_ENV)
        self.assertEqual((s.webhook.repo, s.webhook.owner, s.app_id, s.installation_id,
                          s.workflow, s.ref),
                         ("wlindley/forecast", "wlindley", 6053044, 188885366,
                          "issue-agent.yml", "main"))
        for key in VALID_ENV:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                Settings.from_env({k: v for k, v in VALID_ENV.items() if k != key})
        for override in ({"APP_ID": "abc"}, {"APP_ID": "0"}, {"INSTALLATION_ID": "-5"},
                         {"WORKFLOW": "dir/file.yml"}, {"REF": "bad ref"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Settings.from_env(VALID_ENV | override)


if __name__ == "__main__":
    unittest.main()
