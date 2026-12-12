"""HTTP request handler and environment Settings for webhook-dispatch.

User docs:
    settings = Settings.from_env(os.environ)
    status, body = handle(method, event, sig, raw_body, settings.webhook, dispatcher)

Maintainer docs:
    Design: docs/design/issue-1.md §14.2–§14.4 and docs/design/issue-82.md §7.1.
    `Dispatcher` is the only external boundary here; production wires
    `github_dispatch.GitHubDispatcher` in `main.py`, while unit tests pass a
    hand-written fake. The logger sets `INFO` explicitly because
    `functions-framework` configures the root logger before `main.py` runs.
    Optional `AGENT_LOGINS` defaults to empty for backwards compatibility.
    Secrets, tokens, and comment bodies are never logged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

from boundaries import Dispatcher
from validation import (
    parse_positive_int,
    require_git_ref,
    require_non_empty,
    require_workflow_name,
)
from webhook import Action, WebhookConfig, decide

MAX_BODY_BYTES = 1024 * 1024
_ENV_KEYS = ("REPO", "OWNER", "WORKFLOW", "REF", "APP_ID", "INSTALLATION_ID",
             "WEBHOOK_SECRET", "APP_PRIVATE_KEY")

log = logging.getLogger("webhook_dispatch")
log.setLevel(logging.INFO)


def _parse_agent_logins(raw: str | None) -> frozenset[str]:
    if not raw or not raw.strip():
        return frozenset()
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValueError("AGENT_LOGINS must be comma-separated non-empty logins")
    return frozenset(parts)


@dataclass(frozen=True)
class Settings:
    webhook: WebhookConfig
    app_id: int
    installation_id: int
    workflow: str
    ref: str
    private_key_pem: str

    def __post_init__(self) -> None:
        require_workflow_name(self.workflow, "WORKFLOW")
        require_git_ref(self.ref, "REF")
        require_non_empty(self.private_key_pem, "APP_PRIVATE_KEY")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        missing = [key for key in _ENV_KEYS if not env.get(key)]
        if missing:
            raise ValueError(f"missing environment variables: {', '.join(missing)}")
        return cls(
            webhook=WebhookConfig(
                env["REPO"],
                env["OWNER"],
                env["WEBHOOK_SECRET"],
                agent_logins=_parse_agent_logins(env.get("AGENT_LOGINS")),
                default_branch=env["REF"],
            ),
            app_id=parse_positive_int(env["APP_ID"], "APP_ID"),
            installation_id=parse_positive_int(env["INSTALLATION_ID"], "INSTALLATION_ID"),
            workflow=env["WORKFLOW"],
            ref=env["REF"],
            private_key_pem=env["APP_PRIVATE_KEY"],
        )


def handle(method: str, event: str, sig: str, body: bytes,
           config: WebhookConfig, dispatcher: Dispatcher) -> tuple[int, str]:
    if method.upper() != "POST":
        log.info("rejected: method %s", method)
        return 405, "method not allowed"
    if len(body) > MAX_BODY_BYTES:
        log.warning("rejected: body too large (%d bytes)", len(body))
        return 413, "payload too large"
    decision = decide(event, sig, body, config)
    if decision.action is Action.DISPATCH:
        return _dispatch(decision.http_status, decision.reason, dispatcher)
    level = logging.WARNING if decision.http_status >= 400 else logging.INFO
    log.log(level, "%s: %s", decision.action.value, decision.reason)
    return decision.http_status, decision.reason


def _dispatch(status: int, reason: str, dispatcher: Dispatcher) -> tuple[int, str]:
    try:
        dispatcher.dispatch()
    except Exception as exc:
        log.error("dispatch failed: %s: %s", type(exc).__name__, exc)
        return 502, "dispatch failed"
    log.info("dispatch: %s", reason)
    return status, "dispatched"
