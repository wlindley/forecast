from __future__ import annotations

import json
import threading
from dataclasses import dataclass, replace

from issue_agent.agy_runner import AgentRunner, RunResult

Chain = tuple[str | None, ...]
TIERS = ("heavy", "light")
_QUOTA_ERROR_MARKER = "quota"
_QUOTA_OUTPUT_MARKER = "RESOURCE_EXHAUSTED"


@dataclass(frozen=True)
class ModelChains:
    heavy: Chain
    light: Chain

    @classmethod
    def parse(cls, text: str) -> ModelChains:
        raw = json.loads(text)
        return cls(*(_chain(raw, tier) for tier in TIERS))

    @property
    def models(self) -> Chain:
        return tuple(dict.fromkeys((*self.heavy, *self.light)))


def _chain(raw: dict, tier: str) -> Chain:
    chain = raw.get(tier)
    if not isinstance(chain, list) or not chain:
        raise ValueError(f"models.json: tier {tier!r} must be a non-empty list")
    for slug in chain:
        if slug is not None and not isinstance(slug, str):
            raise ValueError(f"models.json: tier {tier!r} has non-string slug {slug!r}")
    return tuple(chain)


def is_quota_error(result: RunResult) -> bool:
    if result.ok:
        return False
    return (_QUOTA_ERROR_MARKER in result.error.lower()
            or _QUOTA_OUTPUT_MARKER in result.output)


class FallbackRunner:

    def __init__(self, inner: AgentRunner, chain: Chain):
        self._inner = inner
        self._chain = chain
        self._exhausted: set[str | None] = set()
        self._lock = threading.Lock()

    def _is_exhausted(self, candidate: str | None) -> bool:
        with self._lock:
            return candidate in self._exhausted

    def _mark_exhausted(self, candidate: str | None) -> None:
        with self._lock:
            self._exhausted.add(candidate)

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        for candidate in self._chain:
            if self._is_exhausted(candidate):
                continue
            result = replace(self._inner.run(prompt, cwd, candidate), model=candidate)
            if result.ok or not is_quota_error(result):
                return result
            self._mark_exhausted(candidate)
        return RunResult(False, "all models out of quota")
