"""Shared conservative API-equivalent USD rate table and token usage primitives.

User docs:
    Import `TokenUsage`, `ModelRates`, `model_family`, `rates_for_model`,
    `estimate_usd`, and `rate_table_dict` from `forecast_common` to compute
    consistent Estimated API-Equivalent USD across `code_review` and
    `status_page` (`ops_harness`).

Maintainer docs:
    Stdlib-only leaf module in `forecast_common` (depends only on
    `forecast_common.validation`). Rates are conservative API-equivalent USD
    per 1M tokens so subscription-quota workloads never understate cost.
"""
from __future__ import annotations

from dataclasses import dataclass

from forecast_common.validation import require_finite_float, require_non_neg_int

RATE_TABLE_VERSION = "v1"


@dataclass(frozen=True)
class ModelRates:
    """Estimated API-equivalent USD per 1M input, output, and cached-input tokens."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: float

    def __post_init__(self) -> None:
        for field_name in ("input_per_m", "output_per_m", "cache_read_per_m"):
            val = require_finite_float(getattr(self, field_name), field_name)
            if val < 0.0:
                raise ValueError(f"{field_name} must be >= 0, got {val!r}")
            object.__setattr__(self, field_name, val)

    def to_dict(self) -> dict[str, float]:
        return {
            "inputPerM": self.input_per_m,
            "outputPerM": self.output_per_m,
            "cacheReadPerM": self.cache_read_per_m,
        }


@dataclass(frozen=True)
class TokenUsage:
    """Non-negative LLM token counts for one invocation or aggregate bucket."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def __post_init__(self) -> None:
        require_non_neg_int(self.input_tokens, "input_tokens")
        require_non_neg_int(self.output_tokens, "output_tokens")
        require_non_neg_int(self.cache_read_tokens, "cache_read_tokens")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


FAMILY_RATES: tuple[tuple[str, ModelRates], ...] = (
    ("opus", ModelRates(input_per_m=15.0, output_per_m=75.0, cache_read_per_m=1.5)),
    ("sonnet", ModelRates(input_per_m=3.0, output_per_m=15.0, cache_read_per_m=0.3)),
    ("haiku", ModelRates(input_per_m=0.8, output_per_m=4.0, cache_read_per_m=0.08)),
    ("gemini", ModelRates(input_per_m=1.25, output_per_m=5.0, cache_read_per_m=0.31)),
)
FALLBACK_RATE = ModelRates(input_per_m=5.0, output_per_m=25.0, cache_read_per_m=0.5)


def model_family(model_id: str | None) -> str:
    """Map a raw model identifier to its canonical family (`opus|sonnet|haiku|gemini|other`)."""
    if not model_id:
        return "other"
    low = model_id.lower()
    for family, _ in FAMILY_RATES:
        if family in low:
            return family
    return "other"


def rates_for_model(model_id: str | None) -> ModelRates:
    """Resolve conservative per-million-token USD rates for `model_id`."""
    family = model_family(model_id)
    for token, rate in FAMILY_RATES:
        if token == family:
            return rate
    return FALLBACK_RATE


def estimate_usd(model_id: str | None, usage: TokenUsage) -> float:
    """Estimate conservative API-equivalent USD cost from `model_id` and `TokenUsage`."""
    rate = rates_for_model(model_id)
    non_cached_input = max(0, usage.input_tokens - usage.cache_read_tokens)
    usd = (
        (non_cached_input * rate.input_per_m)
        + (usage.cache_read_tokens * rate.cache_read_per_m)
        + (usage.output_tokens * rate.output_per_m)
    ) / 1_000_000.0
    return round(usd, 6)


def rate_table_dict() -> dict[str, dict[str, float]]:
    """Return a JSON-serializable copy of all family rates plus `other` fallback."""
    table = {family: rate.to_dict() for family, rate in FAMILY_RATES}
    table["other"] = FALLBACK_RATE.to_dict()
    return table
