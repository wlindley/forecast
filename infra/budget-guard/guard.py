"""Pure budget-cap rules: one Cloud Billing budget alert -> one Decision.

User docs:
    config = GuardConfig(budget_name="agents-monthly")   # stop at 100%, unlink at 150%
    decision = decide(pubsub_message_data, config)       # bytes or str (JSON)
    decision.action   # Action.NONE / Action.STOP_VM / Action.UNLINK_BILLING
    decision.reason   # one human-readable line for the function log

Maintainer docs:
    Design: docs/design/issue-1.md §11.2. The alert format is Cloud Billing's
    programmatic budget notification (budgetDisplayName, costAmount,
    budgetAmount, ...). Only *actual* spend (costAmount) is compared, so
    forecast alerts never trigger an action; forecasts only email.
    `decide` never raises on bad input: a raising function makes Pub/Sub
    redeliver the same message forever, so malformed input is NONE plus a
    reason the caller logs. No I/O here; GCP calls live behind CloudActions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    NONE = "none"
    STOP_VM = "stop_vm"
    UNLINK_BILLING = "unlink_billing"


@dataclass(frozen=True)
class GuardConfig:
    budget_name: str
    stop_at: float = 1.0
    unlink_at: float = 1.5

    def __post_init__(self):
        if not self.budget_name:
            raise ValueError("budget_name must be non-empty")
        if self.stop_at <= 0 or self.unlink_at < self.stop_at:
            raise ValueError("need 0 < stop_at <= unlink_at")


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    malformed: bool = False


class _Malformed(Exception):
    pass


def decide(message: bytes | str, config: GuardConfig) -> Decision:
    try:
        name, cost, budget = _parse(message)
    except _Malformed as exc:
        return Decision(Action.NONE, f"malformed alert: {exc}", malformed=True)
    if name != config.budget_name:
        return Decision(Action.NONE, f"ignored: budget {name!r} is not {config.budget_name!r}")
    ratio = cost / budget
    return Decision(_action_for(ratio, config), f"spend {cost:.2f}/{budget:.2f} = {ratio:.0%}")


def _action_for(ratio: float, config: GuardConfig) -> Action:
    if ratio >= config.unlink_at:
        return Action.UNLINK_BILLING
    if ratio >= config.stop_at:
        return Action.STOP_VM
    return Action.NONE


def _parse(message: bytes | str) -> tuple[str, float, float]:
    try:
        raw = json.loads(message)
    except (ValueError, UnicodeDecodeError) as exc:
        raise _Malformed(f"not JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise _Malformed("not a JSON object")
    name = raw.get("budgetDisplayName")
    if not isinstance(name, str):
        raise _Malformed("budgetDisplayName missing")
    budget = _number(raw, "budgetAmount")
    if budget <= 0:
        raise _Malformed("budgetAmount must be positive")
    return name, _number(raw, "costAmount"), budget


def _number(raw: dict, key: str) -> float:
    value = raw.get(key)
    # bool is an int subclass; True must not read as a cost of 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Malformed(f"{key} missing or not a number")
    return float(value)
