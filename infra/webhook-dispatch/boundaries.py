"""External GitHub dispatch and HTTP POST boundary protocols for `webhook-dispatch`.

User docs:
    Implement `Dispatcher` or `HttpPost` for production adapters or
    deterministic unit-test fakes.

Maintainer docs:
    Stdlib-only standalone leaf module deployed alongside `main.py` in the
    `infra/webhook-dispatch` Cloud Function so `handler.py`,
    `github_dispatch.py`, and `tests/fakes.py` share one boundary contract.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class Dispatcher(Protocol):
    def dispatch(self) -> None: ...


class HttpPost(Protocol):
    def __call__(self, url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, str]: ...
