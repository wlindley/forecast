"""Boundary tests for webhook.py (HMAC verification and event filtering)."""
from __future__ import annotations

import hashlib
import hmac
import json
import unittest

from webhook import Action, WebhookConfig, decide, verify_signature

SECRET = "test-webhook-secret"
CONFIG = WebhookConfig(repo="wlindley/forecast", owner="wlindley", webhook_secret=SECRET)


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def event_body(section: str, action: str, body: object, *,
               repo: str = "wlindley/forecast", sender: str = "wlindley") -> bytes:
    return json.dumps({
        "action": action, "repository": {"full_name": repo},
        "sender": {"login": sender}, section: {"body": body},
    }).encode()


class WebhookTest(unittest.TestCase):
    def test_config_validation(self):
        bad = (("", "wlindley", SECRET), ("noslash", "wlindley", SECRET),
               ("wlindley/", "wlindley", SECRET), ("/forecast", "wlindley", SECRET),
               ("wlindley/forecast", "", SECRET), ("wlindley/forecast", "wlindley", ""))
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                WebhookConfig(*args)

    def test_verify_signature(self):
        body = b'{"ok":true}'
        valid = sign(body)
        self.assertTrue(verify_signature(body, valid, SECRET))
        hex_only = valid.removeprefix("sha256=")
        for bad in ("", "sha1=" + hex_only, hex_only, sign(body, "other"), sign(b"other")):
            with self.subTest(sig=bad):
                self.assertFalse(verify_signature(body, bad, SECRET))
        self.assertFalse(verify_signature(body, sign(body, ""), ""))

    def test_signature_ping_and_malformed_json(self):
        d = decide("pull_request_review", "sha256=bad", b"not-json", CONFIG)
        self.assertEqual((d.action, d.http_status), (Action.IGNORE, 401))
        ping = b'{"zen":"Keep it logically awesome."}'
        d = decide("ping", sign(ping), ping, CONFIG)
        self.assertEqual((d.action, d.http_status, d.reason), (Action.PING, 200, "pong"))
        self.assertEqual(decide("ping", "sha256=bad", ping, CONFIG).http_status, 401)
        for raw in (b"{bad", b"\xff\xfe", b"[1, 2]", b'"str"', b"null"):
            with self.subTest(raw=raw):
                d = decide("pull_request_review", sign(raw), raw, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 400))

    def test_repo_sender_and_unrelated_events_ignored(self):
        cases = (
            ("pull_request_review", event_body("review", "submitted", "hi", repo="wlindley/other")),
            ("pull_request_review", event_body("review", "submitted", "hi", sender="stranger")),
            ("pull_request_review", event_body("review", "submitted", "hi", sender="forecast-agent[bot]")),
            ("pull_request_review", event_body("review", "submitted", "hi", sender="")),
            ("push", event_body("review", "submitted", "hi")),
        )
        for event, body in cases:
            with self.subTest(event=event):
                d = decide(event, sign(body), body, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))

    def test_actionable_reviews_and_comments_dispatch(self):
        cases = (("pull_request_review", "review", "submitted", "Fix the timeout."),
                 ("pull_request_review", "review", "edited", "Updated note."),
                 ("pull_request_review_comment", "comment", "created", "Extract helper."),
                 ("pull_request_review_comment", "comment", "edited", "Nit: rename."))
        for event, section, action, text in cases:
            with self.subTest(event=event, action=action):
                body = event_body(section, action, text)
                d = decide(event, sign(body), body, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.DISPATCH, 202))
                self.assertNotIn(text, d.reason)

    def test_empty_or_non_actionable_reviews_ignored(self):
        cases = (("pull_request_review", "review", "submitted", ""),
                 ("pull_request_review", "review", "submitted", "  \n\t "),
                 ("pull_request_review", "review", "submitted", None),
                 ("pull_request_review", "review", "dismissed", "Dismissing"),
                 ("pull_request_review_comment", "comment", "created", ""),
                 ("pull_request_review_comment", "comment", "created", "   "),
                 ("pull_request_review_comment", "comment", "created", None),
                 ("pull_request_review_comment", "comment", "deleted", "Old note"))
        for event, section, action, text in cases:
            with self.subTest(event=event, action=action, text=text):
                body = event_body(section, action, text)
                d = decide(event, sign(body), body, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))


if __name__ == "__main__":
    unittest.main()
