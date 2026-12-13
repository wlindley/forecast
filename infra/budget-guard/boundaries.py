from __future__ import annotations

from typing import Protocol


class CloudActions(Protocol):
    def stop_vm(self) -> None: ...

    def unlink_billing(self) -> None: ...
