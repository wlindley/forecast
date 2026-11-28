"""Acts on a budget Decision through the CloudActions boundary.

User docs:
    settings = Settings.from_env(os.environ)   # PROJECT, ZONE, INSTANCE, BUDGET_NAME
    handle(message_data, settings.guard, actions)  # actions: any CloudActions
    Logs every decision on the "budget_guard" logger (malformed alerts as
    WARNING) and returns it.

Maintainer docs:
    `CloudActions` is the only external boundary (GCP APIs). Production uses
    gcp_actions.GcpActions; tests use a hand-written recording fake. Errors
    raised by an action propagate on purpose: the function run fails visibly
    in Cloud Logging, and the next budget notification (~every 30 min) tries
    again. UNLINK_BILLING doesn't stop the VM first: without billing every
    paid service stops anyway.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from guard import Action, Decision, GuardConfig, decide

log = logging.getLogger("budget_guard")
_ENV_KEYS = ("PROJECT", "ZONE", "INSTANCE", "BUDGET_NAME")


class CloudActions(Protocol):
    def stop_vm(self) -> None: ...

    def unlink_billing(self) -> None: ...


@dataclass(frozen=True)
class Settings:
    project: str
    zone: str
    instance: str
    guard: GuardConfig

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        missing = [key for key in _ENV_KEYS if not env.get(key)]
        if missing:
            raise ValueError(f"missing environment variables: {', '.join(missing)}")
        return cls(env["PROJECT"], env["ZONE"], env["INSTANCE"],
                   GuardConfig(budget_name=env["BUDGET_NAME"]))


def handle(message: bytes | str, config: GuardConfig, actions: CloudActions) -> Decision:
    decision = decide(message, config)
    level = logging.WARNING if decision.malformed else logging.INFO
    log.log(level, "%s: %s", decision.action.value, decision.reason)
    _effects(actions)[decision.action]()
    return decision


def _effects(actions: CloudActions) -> dict[Action, Callable[[], None]]:
    return {Action.NONE: lambda: None,
            Action.STOP_VM: actions.stop_vm,
            Action.UNLINK_BILLING: actions.unlink_billing}
