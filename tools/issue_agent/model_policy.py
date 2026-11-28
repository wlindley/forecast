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
    captured on the VM (design §10.2). `FallbackRunner` lands here in PR 3.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from issue_agent.agy_runner import RunResult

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
