from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class Dispatcher(Protocol):
    def dispatch(self) -> None: ...


class HttpPost(Protocol):
    def __call__(self, url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, str]: ...
