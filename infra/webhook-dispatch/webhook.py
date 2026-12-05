"""Pure GitHub webhook verification and PR-review event filtering.

User docs:
    config = WebhookConfig(repo="wlindley/forecast", owner="wlindley", webhook_secret=...)
    decision = decide(event, sig_header, body, config)
    # decision.action (IGNORE/PING/DISPATCH), decision.http_status, decision.reason

Maintainer docs:
    Design: docs/design/issue-1.md §14.2. Signature verification runs before
    JSON parsing so unauthenticated traffic never reaches the parser or GitHub
    API. Ignored valid events return HTTP 200 so GitHub doesn't flag failed
    deliveries. Review/comment bodies are never echoed into Decision.reason.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from enum import Enum

_SIG_PREFIX = "sha256="
# Actionable webhook events -> (allowed payload actions, object key holding "body").
_EVENT_RULES: dict[str, tuple[frozenset[str], str]] = {
    "pull_request_review": (frozenset({"submitted", "edited"}), "review"),
    "pull_request_review_comment": (frozenset({"created", "edited"}), "comment"),
}


class Action(Enum):
    IGNORE = "ignore"
    PING = "ping"
    DISPATCH = "dispatch"


@dataclass(frozen=True)
class WebhookConfig:
    repo: str
    owner: str
    webhook_secret: str

    def __post_init__(self) -> None:
        parts = self.repo.split("/")
        if len(parts) != 2 or not all(p and p == p.strip() for p in parts):
            raise ValueError("repo must be in 'owner/name' format")
        if not self.owner or self.owner != self.owner.strip():
            raise ValueError("owner must be non-empty")
        if not self.webhook_secret:
            raise ValueError("webhook_secret must be non-empty")


@dataclass(frozen=True)
class Decision:
    action: Action
    http_status: int
    reason: str


def verify_signature(body: bytes, sig_header: str, secret: str) -> bool:
    if not secret or not sig_header.startswith(_SIG_PREFIX):
        return False
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"{_SIG_PREFIX}{digest}", sig_header)


def decide(event: str, sig_header: str, body: bytes, config: WebhookConfig) -> Decision:
    if not verify_signature(body, sig_header, config.webhook_secret):
        return Decision(Action.IGNORE, 401, "invalid or missing signature")
    payload = _parse_json_object(body)
    if payload is None:
        return Decision(Action.IGNORE, 400, "malformed JSON object")
    if event == "ping":
        return Decision(Action.PING, 200, "pong")
    repo = _nested_str(payload, "repository", "full_name")
    if repo != config.repo:
        return Decision(Action.IGNORE, 200, f"ignored: repo {repo!r} != {config.repo!r}")
    sender = _nested_str(payload, "sender", "login")
    if sender != config.owner:
        return Decision(Action.IGNORE, 200, f"ignored: sender {sender!r} != {config.owner!r}")
    return _decide_event(event, payload)


def _parse_json_object(body: bytes) -> dict | None:
    try:
        raw = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _nested_str(payload: dict, outer: str, inner: str) -> str:
    section = payload.get(outer)
    value = section.get(inner) if isinstance(section, dict) else None
    return value if isinstance(value, str) else ""


def _decide_event(event: str, payload: dict) -> Decision:
    rule = _EVENT_RULES.get(event)
    if rule is None:
        return Decision(Action.IGNORE, 200, f"ignored: event {event!r}")
    allowed, section = rule
    action = payload.get("action")
    if not isinstance(action, str) or action not in allowed:
        return Decision(Action.IGNORE, 200, f"ignored: {event} action {action!r}")
    if not _nested_str(payload, section, "body").strip():
        return Decision(Action.IGNORE, 200, f"ignored: {event}.{action} empty body")
    return Decision(Action.DISPATCH, 202, f"dispatched: {event}.{action}")
