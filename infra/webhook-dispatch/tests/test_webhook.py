"""Boundary tests for webhook.py (HMAC verification and event filtering)."""
from __future__ import annotations

import hashlib
import hmac
import json
import unittest

from webhook import Action, WebhookConfig, decide, verify_signature

SECRET = "test-webhook-secret"
AGENT = "forecast-agent[bot]"
CONFIG = WebhookConfig(repo="wlindley/forecast", owner="wlindley", webhook_secret=SECRET)
AGENT_CONFIG = WebhookConfig(
    repo="wlindley/forecast", owner="wlindley", webhook_secret=SECRET,
    agent_logins=frozenset({AGENT}),
)


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def event_body(section: str, action: str, body: object, *,
               repo: str = "wlindley/forecast", sender: str = "wlindley",
               state: object = None) -> bytes:
    payload_section: dict[str, object] = {"body": body}
    if state is not None:
        payload_section["state"] = state
    return json.dumps({
        "action": action, "repository": {"full_name": repo},
        "sender": {"login": sender}, section: payload_section,
    }).encode()


def push_body(ref: object = "refs/heads/main", *, deleted: object = False,
              repo: str = "wlindley/forecast", sender: str = "wlindley") -> bytes:
    return json.dumps({
        "ref": ref, "deleted": deleted,
        "repository": {"full_name": repo}, "sender": {"login": sender},
    }).encode()


def check_run_body(
    *, action: object = "completed", name: object = "unit-tests",
    conclusion: object = "failure", head_branch: object = "issue-82-pr1",
    repo: str = "wlindley/forecast", sender: str = AGENT,
) -> bytes:
    return json.dumps({
        "action": action,
        "repository": {"full_name": repo},
        "sender": {"login": sender},
        "check_run": {
            "name": name,
            "conclusion": conclusion,
            "check_suite": {"head_branch": head_branch},
        },
    }).encode()


class WebhookTest(unittest.TestCase):
    def test_config_validation(self):
        bad = (("", "wlindley", SECRET), ("noslash", "wlindley", SECRET),
               ("wlindley/", "wlindley", SECRET), ("/forecast", "wlindley", SECRET),
               ("wlindley/forecast", "", SECRET), ("wlindley/forecast", "wlindley", ""))
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                WebhookConfig(*args)
        bad_kw = (
            {"agent_logins": frozenset({""})},
            {"agent_logins": frozenset({" bot "})},
            {"default_branch": ""},
            {"default_branch": "bad branch"},
            {"required_check": ""},
            {"required_check": " unit-tests "},
        )
        for kwargs in bad_kw:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                WebhookConfig("wlindley/forecast", "wlindley", SECRET, **kwargs)
        self.assertEqual(AGENT_CONFIG.trusted_pushers, frozenset({"wlindley", AGENT}))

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
            ("pull_request_review", event_body("review", "submitted", "hi", sender=AGENT)),
            ("pull_request_review", event_body("review", "submitted", "", sender=AGENT, state="approved")),
            ("pull_request_review", event_body("review", "submitted", "", sender="stranger", state="approved")),
            ("pull_request_review_comment", event_body("comment", "created", "hi", sender=AGENT)),
            ("pull_request_review", event_body("review", "submitted", "hi", sender="")),
            ("push", event_body("review", "submitted", "hi")),
            ("issues", event_body("issue", "opened", "hi")),
        )
        for event, body in cases:
            with self.subTest(event=event, body=body):
                d = decide(event, sign(body), body, AGENT_CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))

    def test_actionable_reviews_and_comments_dispatch(self):
        cases = (("pull_request_review", "review", "submitted", "Fix the timeout.", "commented"),
                 ("pull_request_review", "review", "edited", "Updated note.", "commented"),
                 ("pull_request_review", "review", "submitted", "", "approved"),
                 ("pull_request_review", "review", "submitted", None, "APPROVED"),
                 ("pull_request_review", "review", "submitted", "   ", "approved"),
                 ("pull_request_review", "review", "submitted", "LGTM!", "approved"),
                 ("pull_request_review_comment", "comment", "created", "Extract helper.", None),
                 ("pull_request_review_comment", "comment", "edited", "Nit: rename.", None))
        for event, section, action, text, state in cases:
            with self.subTest(event=event, action=action, state=state, text=text):
                body = event_body(section, action, text, state=state)
                d = decide(event, sign(body), body, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.DISPATCH, 202))
                if text and text.strip():
                    self.assertNotIn(text, d.reason)

    def test_empty_or_non_actionable_reviews_ignored(self):
        cases = (("pull_request_review", "review", "submitted", "", None),
                 ("pull_request_review", "review", "submitted", "  \n\t ", "commented"),
                 ("pull_request_review", "review", "submitted", None, "changes_requested"),
                 ("pull_request_review", "review", "edited", "", "approved"),
                 ("pull_request_review", "review", "dismissed", "Dismissing", "approved"),
                 ("pull_request_review_comment", "comment", "created", "", None),
                 ("pull_request_review_comment", "comment", "created", "   ", None),
                 ("pull_request_review_comment", "comment", "created", None, None),
                 ("pull_request_review_comment", "comment", "deleted", "Old note", None))
        for event, section, action, text, state in cases:
            with self.subTest(event=event, action=action, text=text, state=state):
                body = event_body(section, action, text, state=state)
                d = decide(event, sign(body), body, CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))

    def test_push_to_default_branch_dispatches_and_filters(self):
        for sender in ("wlindley", AGENT):
            with self.subTest(sender=sender):
                body = push_body("refs/heads/main", sender=sender)
                d = decide("push", sign(body), body, AGENT_CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.DISPATCH, 202))
        ignored = (
            (CONFIG, push_body("refs/heads/main", sender=AGENT)),
            (AGENT_CONFIG, push_body("refs/heads/main", sender="stranger")),
            (AGENT_CONFIG, push_body("refs/heads/main", deleted=True)),
            (AGENT_CONFIG, push_body("refs/heads/feature")),
            (AGENT_CONFIG, push_body("refs/tags/v1")),
            (AGENT_CONFIG, push_body(None)),
        )
        for cfg, body in ignored:
            with self.subTest(cfg=cfg.agent_logins, body=body):
                d = decide("push", sign(body), body, cfg)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))
        custom = WebhookConfig("wlindley/forecast", "wlindley", SECRET, default_branch="trunk")
        trunk = push_body("refs/heads/trunk")
        self.assertEqual(decide("push", sign(trunk), trunk, custom).action, Action.DISPATCH)
        main = push_body("refs/heads/main")
        self.assertEqual(decide("push", sign(main), main, custom).action, Action.IGNORE)

    def test_check_run_failed_required_check_on_pr_branch_dispatches(self):
        for sender, conclusion in (("wlindley", "failure"), (AGENT, "failure"), (AGENT, "timed_out")):
            with self.subTest(sender=sender, conclusion=conclusion):
                body = check_run_body(sender=sender, conclusion=conclusion)
                d = decide("check_run", sign(body), body, AGENT_CONFIG)
                self.assertEqual((d.action, d.http_status), (Action.DISPATCH, 202))
        ignored = (
            (CONFIG, check_run_body(sender=AGENT)),
            (AGENT_CONFIG, check_run_body(sender="stranger")),
            (AGENT_CONFIG, check_run_body(action="created")),
            (AGENT_CONFIG, check_run_body(name="lint")),
            (AGENT_CONFIG, check_run_body(conclusion="success")),
            (AGENT_CONFIG, check_run_body(conclusion="cancelled")),
            (AGENT_CONFIG, check_run_body(conclusion=None)),
            (AGENT_CONFIG, check_run_body(head_branch="main")),
            (AGENT_CONFIG, check_run_body(head_branch="")),
            (AGENT_CONFIG, check_run_body(head_branch=None)),
        )
        for cfg, body in ignored:
            with self.subTest(cfg=cfg.agent_logins, body=body):
                d = decide("check_run", sign(body), body, cfg)
                self.assertEqual((d.action, d.http_status), (Action.IGNORE, 200))


if __name__ == "__main__":
    unittest.main()
