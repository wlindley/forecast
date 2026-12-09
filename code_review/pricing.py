"""Estimated API-equivalent USD cost calculation for judge models.

User docs:
    Call `estimate_usd(model_id, usage)` to estimate API-equivalent dollar cost
    from token counts for monthly spend telemetry and optional USD budget caps.

Maintainer docs:
    Depends only on `code_review.models` (stdlib-only). Rates represent
    conservative API-equivalent USD per million tokens so telemetry never
    understates spend when a model family changes.
"""
from __future__ import annotations

from dataclasses import dataclass

from code_review.telemetry import TokenUsage


@dataclass(frozen=True)
class ModelRates:
    """Estimated API-equivalent USD per 1M input/output/cached-input tokens."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: float


_FAMILY_RATES: tuple[tuple[str, ModelRates], ...] = (
    ("opus", ModelRates(input_per_m=15.0, output_per_m=75.0, cache_read_per_m=1.5)),
    ("sonnet", ModelRates(input_per_m=3.0, output_per_m=15.0, cache_read_per_m=0.3)),
    ("haiku", ModelRates(input_per_m=0.8, output_per_m=4.0, cache_read_per_m=0.08)),
    ("gemini", ModelRates(input_per_m=1.25, output_per_m=5.0, cache_read_per_m=0.31)),
)
_FALLBACK_RATE = ModelRates(input_per_m=5.0, output_per_m=25.0, cache_read_per_m=0.5)


def rates_for_model(model_id: str) -> ModelRates:
    """Resolve conservative per-million-token USD rates for `model_id`."""
    low = model_id.lower()
    for token, rate in _FAMILY_RATES:
        if token in low:
            return rate
    return _FALLBACK_RATE


def estimate_usd(model_id: str, usage: TokenUsage) -> float:
    """Estimate USD cost for one judge invocation from its `TokenUsage`."""
    rate = rates_for_model(model_id)
    non_cached_input = max(0, usage.input_tokens - usage.cache_read_tokens)
    usd = (
        (non_cached_input * rate.input_per_m)
        + (usage.cache_read_tokens * rate.cache_read_per_m)
        + (usage.output_tokens * rate.output_per_m)
    ) / 1_000_000.0
    return round(usd, 6)
