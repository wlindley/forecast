"""Boundary tests for handler.py (HTTP guards, dispatch wiring, Settings.from_env)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import unittest

from handler import MAX_BODY_BYTES, Settings, handle
from tests.fakes import FakeDispatcher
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
        self.assertEqual((s.webhook.repo, s.webhook.owner, s.webhook.agent_logins,
                          s.webhook.default_branch, s.app_id, s.installation_id,
                          s.workflow, s.ref),
                         ("wlindley/forecast", "wlindley", frozenset(), "main",
                          6053044, 188885366, "issue-agent.yml", "main"))
        for raw, expected in (
            ("", frozenset()),
            ("   ", frozenset()),
            ("forecast-agent[bot]", frozenset({"forecast-agent[bot]"})),
            (" bot-a , bot-b ", frozenset({"bot-a", "bot-b"})),
        ):
            with self.subTest(agent_logins=raw):
                parsed = Settings.from_env(VALID_ENV | {"AGENT_LOGINS": raw})
                self.assertEqual(parsed.webhook.agent_logins, expected)
        trunk = Settings.from_env(VALID_ENV | {"REF": "trunk"})
        self.assertEqual(trunk.webhook.default_branch, "trunk")
        for key in VALID_ENV:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                Settings.from_env({k: v for k, v in VALID_ENV.items() if k != key})
        for override in ({"APP_ID": "abc"}, {"APP_ID": "0"}, {"INSTALLATION_ID": "-5"},
                         {"WORKFLOW": "dir/file.yml"}, {"REF": "bad ref"},
                         {"AGENT_LOGINS": ","}, {"AGENT_LOGINS": "bot-a,"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Settings.from_env(VALID_ENV | override)

    def test_bare_owner_approval_dispatches_via_handle(self):
        disp = FakeDispatcher()
        body = json.dumps({
            "action": "submitted", "repository": {"full_name": "wlindley/forecast"},
            "sender": {"login": "wlindley"}, "review": {"state": "approved", "body": ""},
        }).encode()
        with self.assertLogs("webhook_dispatch", level=logging.INFO):
            res = handle("POST", "pull_request_review", sign(body), body, CONFIG, disp)
        self.assertEqual((res, disp.calls), ((202, "dispatched"), 1))


if __name__ == "__main__":
    unittest.main()
