"""HTTP request handler and environment Settings for webhook-dispatch.

User docs:
    settings = Settings.from_env(os.environ)
    status, body = handle(method, event, sig, raw_body, settings.webhook, dispatcher)

Maintainer docs:
    Design: docs/design/issue-1.md §14.2–§14.4. `Dispatcher` is the only
    external boundary here; production wires `github_dispatch.GitHubDispatcher`
    in `main.py`, while unit tests pass a hand-written fake. The logger sets
    `INFO` explicitly because `functions-framework` configures the root logger
    before `main.py` runs. Secrets, tokens, and comment bodies are never logged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Protocol

from webhook import Action, WebhookConfig, decide

MAX_BODY_BYTES = 1024 * 1024
_ENV_KEYS = ("REPO", "OWNER", "WORKFLOW", "REF", "APP_ID", "INSTALLATION_ID",
             "WEBHOOK_SECRET", "APP_PRIVATE_KEY")

log = logging.getLogger("webhook_dispatch")
log.setLevel(logging.INFO)


class Dispatcher(Protocol):
    def dispatch(self) -> None: ...


@dataclass(frozen=True)
class Settings:
    webhook: WebhookConfig
    app_id: int
    installation_id: int
    workflow: str
    ref: str
    private_key_pem: str

    def __post_init__(self) -> None:
        if not self.workflow or "/" in self.workflow or any(c.isspace() for c in self.workflow):
            raise ValueError("WORKFLOW must be a single filename without whitespace")
        if not self.ref or any(c.isspace() for c in self.ref):
            raise ValueError("REF must be non-empty without whitespace")
        if not self.private_key_pem:
            raise ValueError("APP_PRIVATE_KEY must be non-empty")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        missing = [key for key in _ENV_KEYS if not env.get(key)]
        if missing:
            raise ValueError(f"missing environment variables: {', '.join(missing)}")
        return cls(
            webhook=WebhookConfig(env["REPO"], env["OWNER"], env["WEBHOOK_SECRET"]),
            app_id=_positive_int(env["APP_ID"], "APP_ID"),
            installation_id=_positive_int(env["INSTALLATION_ID"], "INSTALLATION_ID"),
            workflow=env["WORKFLOW"],
            ref=env["REF"],
            private_key_pem=env["APP_PRIVATE_KEY"],
        )


def _positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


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
