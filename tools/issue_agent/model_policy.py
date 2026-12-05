"""Model fallback configuration and quota-error classification.

User docs:
    chains = ModelChains.parse(Path("tools/issue_agent/models.json").read_text())
    chains.heavy   # ordered models for worker runs, e.g. (None, "claude-opus-5-5-medium")
    chains.light   # ordered models for light work (smoke check)
    chains.models  # every distinct model across tiers, in order
    is_quota_error(run_result)  # True when the failure means "this model is out of quota"
    `None` in a chain means the account's default model (no `--model` flag).

Maintainer docs:
    `models.json` is committed (merging is deploying, design §5.2/§10.2) and
    validated strictly at load so a typo fails before any agy call. The
    quota classifier is deliberately narrow: only quota failures justify
    trying the next model; anything else (auth, unknown slug, timeout) would
    fail the same way on every model. Markers come from the real error
    captured on the VM (design §10.2). `FallbackRunner` wraps any
    `AgentRunner` and remembers exhausted models across calls in one run
    (guarded by a lock for concurrent workers without serializing runs).
"""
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
    """AgentRunner decorator: tries a model chain in order, skipping quota-exhausted models."""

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
            # Never hold _lock across inner.run so sibling worker threads run concurrently.
            result = replace(self._inner.run(prompt, cwd, candidate), model=candidate)
            if result.ok or not is_quota_error(result):
                return result
            self._mark_exhausted(candidate)
        return RunResult(False, "all models out of quota")
