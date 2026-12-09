"""External boundary protocols for the `issue_agent` harness.

User docs:
    Import `AgentRunner` and `RunResult` when typing or implementing agent
    execution boundaries (production runners or hand-written test fakes).

Maintainer docs:
    Leaf module defining the `AgentRunner` protocol and immutable `RunResult`
    value object so higher layers (`agy_runner`, `model_policy`, `smoke`,
    `dispatch`) and `tests/fakes.py` share one explicit boundary contract
    without circular imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class RunResult:
    ok: bool
    error: str = ""
    usage: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""
    model: str | None = None


class AgentRunner(Protocol):
    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult: ...
