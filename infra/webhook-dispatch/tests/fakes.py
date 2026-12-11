"""Hand-written boundary fakes for `webhook-dispatch` unit tests."""
from __future__ import annotations

from collections.abc import Mapping

from boundaries import Dispatcher, HttpPost


class FakePost(HttpPost):
    """Scripted HTTP POST boundary fake recording each request."""

    def __init__(self, responses: list[tuple[int, str]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, str], bytes]] = []

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, str]:
        self.calls.append((url, dict(headers), body))
        return self._responses.pop(0)


class FakeDispatcher(Dispatcher):
    """Counting `Dispatcher` boundary fake with optional injected failure."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self._error = error

    def dispatch(self) -> None:
        self.calls += 1
        if self._error is not None:
            raise self._error
