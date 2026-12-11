"""Hand-written boundary fakes for `budget-guard` unit tests."""
from __future__ import annotations

from boundaries import CloudActions


class FakeActions(CloudActions):
    """Hand-written fake of the GCP boundary: records calls, touches nothing."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def stop_vm(self) -> None:
        self.calls.append("stop_vm")

    def unlink_billing(self) -> None:
        self.calls.append("unlink_billing")
