from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Mapping

from boundaries import CloudActions
from guard import Action, Decision, GuardConfig, decide

log = logging.getLogger("budget_guard")
_ENV_KEYS = ("PROJECT", "ZONE", "INSTANCE", "BUDGET_NAME")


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
