"""Pure GitHub webhook verification and PR/shepherd event filtering.

User docs:
    config = WebhookConfig(
        repo="wlindley/forecast", owner="wlindley", webhook_secret=...,
        agent_logins=frozenset({"forecast-agent[bot]"}),
    )
    decision = decide(event, sig_header, body, config)
    # decision.action (IGNORE/PING/DISPATCH), decision.http_status, decision.reason

Maintainer docs:
    Design: docs/design/issue-1.md §14.2 and docs/design/issue-82.md §7.1.
    Signature verification runs before JSON parsing so unauthenticated traffic
    never reaches the parser or GitHub API. Ignored valid events return HTTP 200
    so GitHub doesn't flag failed deliveries. Review/comment bodies are never
    echoed into Decision.reason. Sender trust is event-scoped: reviews/comments
    require `owner` strictly, while `push` on `default_branch` and failed
    `check_run` events on PR branches allow `owner` or `agent_logins`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from enum import Enum

from validation import require_git_ref, require_non_empty, require_repo_slug

_SIG_PREFIX = "sha256="
# Owner-only review events -> (allowed payload actions, object key holding "body").
_EVENT_RULES: dict[str, tuple[frozenset[str], str]] = {
    "pull_request_review": (frozenset({"submitted", "edited"}), "review"),
    "pull_request_review_comment": (frozenset({"created", "edited"}), "comment"),
}
_FAILED_CONCLUSIONS = frozenset({"failure", "timed_out"})


class Action(Enum):
    IGNORE = "ignore"
    PING = "ping"
    DISPATCH = "dispatch"


def _require_trimmed(value: str, name: str) -> None:
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty without outer whitespace")


@dataclass(frozen=True)
class WebhookConfig:
    repo: str
    owner: str
    webhook_secret: str
    agent_logins: frozenset[str] = frozenset()
    default_branch: str = "main"
    required_check: str = "unit-tests"

    def __post_init__(self) -> None:
        require_repo_slug(self.repo)
        _require_trimmed(self.owner, "owner")
        require_non_empty(self.webhook_secret, "webhook_secret")
        for login in self.agent_logins:
            _require_trimmed(login, "agent_logins entry")
        require_git_ref(self.default_branch, "default_branch")
        _require_trimmed(self.required_check, "required_check")

    @property
    def trusted_pushers(self) -> frozenset[str]:
        return self.agent_logins | {self.owner}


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
    return _decide_event(event, sender, payload, config)


def _parse_json_object(body: bytes) -> dict[str, object] | None:
    try:
        raw = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _nested_str(payload: object, *keys: str) -> str:
    cur: object = payload
    for key in keys:
        if not isinstance(cur, dict):
            return ""
        cur = cur.get(key)
    return cur if isinstance(cur, str) else ""


def _decide_event(
    event: str, sender: str, payload: dict[str, object], config: WebhookConfig
) -> Decision:
    if event in _EVENT_RULES:
        return _decide_review_event(event, sender, payload, config)
    if event == "push":
        return _decide_push(sender, payload, config)
    if event == "check_run":
        return _decide_check_run(sender, payload, config)
    return Decision(Action.IGNORE, 200, f"ignored: event {event!r}")


def _decide_review_event(
    event: str, sender: str, payload: dict[str, object], config: WebhookConfig
) -> Decision:
    if sender != config.owner:
        return Decision(Action.IGNORE, 200, f"ignored: sender {sender!r} != {config.owner!r}")
    allowed, section = _EVENT_RULES[event]
    action = payload.get("action")
    if not isinstance(action, str) or action not in allowed:
        return Decision(Action.IGNORE, 200, f"ignored: {event} action {action!r}")
    if (
        event == "pull_request_review"
        and action == "submitted"
        and _nested_str(payload, "review", "state").lower() == "approved"
    ):
        return Decision(Action.DISPATCH, 202, "dispatched: pull_request_review.approved")
    if not _nested_str(payload, section, "body").strip():
        return Decision(Action.IGNORE, 200, f"ignored: {event}.{action} empty body")
    return Decision(Action.DISPATCH, 202, f"dispatched: {event}.{action}")


def _decide_push(sender: str, payload: dict[str, object], config: WebhookConfig) -> Decision:
    if sender not in config.trusted_pushers:
        return Decision(Action.IGNORE, 200, f"ignored: push sender {sender!r}")
    if payload.get("ref") != f"refs/heads/{config.default_branch}" or bool(payload.get("deleted")):
        return Decision(Action.IGNORE, 200, "ignored: push non-default or deleted ref")
    return Decision(Action.DISPATCH, 202, f"dispatched: push.{config.default_branch}")


def _decide_check_run(
    sender: str, payload: dict[str, object], config: WebhookConfig
) -> Decision:
    if sender not in config.trusted_pushers:
        return Decision(Action.IGNORE, 200, f"ignored: check_run sender {sender!r}")
    if payload.get("action") != "completed":
        return Decision(Action.IGNORE, 200, "ignored: check_run incomplete")
    name = _nested_str(payload, "check_run", "name")
    conclusion = _nested_str(payload, "check_run", "conclusion")
    if name != config.required_check or conclusion not in _FAILED_CONCLUSIONS:
        return Decision(Action.IGNORE, 200, f"ignored: check_run {name!r} {conclusion!r}")
    branch = _nested_str(payload, "check_run", "check_suite", "head_branch")
    if not branch or branch == config.default_branch:
        return Decision(Action.IGNORE, 200, "ignored: check_run non-PR branch")
    return Decision(Action.DISPATCH, 202, f"dispatched: check_run.{conclusion}")
