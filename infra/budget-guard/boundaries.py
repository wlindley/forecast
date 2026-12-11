"""External GCP action boundary protocol for `budget-guard`.

User docs:
    Implement `CloudActions` (`stop_vm`, `unlink_billing`) for production GCP
    adapters or deterministic test fakes passed to `handler.handle`.

Maintainer docs:
    Stdlib-only standalone leaf module deployed alongside `main.py` in the
    `infra/budget-guard` Cloud Function so `handler.py` and `tests/fakes.py`
    share one explicit boundary contract with zero external dependencies.
"""
from __future__ import annotations

from typing import Protocol


class CloudActions(Protocol):
    def stop_vm(self) -> None: ...

    def unlink_billing(self) -> None: ...
