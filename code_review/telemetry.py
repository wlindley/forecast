"""Frozen telemetry, quota, token-usage, and audit-record models for `code_review`.

User docs:
    Import `TokenUsage`, `QuotaUsage`, `SpendEntry`, and `AuditRecord` from
    `code_review` (public facade) or `code_review.telemetry`.

Maintainer docs:
    Depends on `code_review.proxies` and `forecast_common` (stdlib-only).
    Separates judge-health / quota / spend telemetry records from core review
    score models so `pricing.py` and `boundaries/judge.py` stay lightweight.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from code_review.proxies import require_pct_or_none, require_rel_path
from forecast_common.clock import format_iso_utc, parse_iso_utc, require_utc
from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by a judge invocation."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def __post_init__(self) -> None:
        require_non_neg_int(self.input_tokens, "input_tokens")
        require_non_neg_int(self.output_tokens, "output_tokens")
        require_non_neg_int(self.cache_read_tokens, "cache_read_tokens")

    def add(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


@dataclass(frozen=True)
class QuotaUsage:
    """Live account quota usage percentages reported by `agy usage --json`."""

    claude_weekly_used_pct: float | None
    claude_five_hour_used_pct: float | None
    gemini_weekly_used_pct: float | None = None
    gemini_five_hour_used_pct: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "claude_weekly_used_pct", "claude_five_hour_used_pct",
            "gemini_weekly_used_pct", "gemini_five_hour_used_pct",
        ):
            object.__setattr__(self, name, require_pct_or_none(getattr(self, name), name))

    @property
    def claude_max_used_pct(self) -> float | None:
        vals = [v for v in (self.claude_weekly_used_pct, self.claude_five_hour_used_pct) if v is not None]
        return max(vals) if vals else None

    def exceeds_claude_limit(self, max_pct: float) -> bool:
        peak = self.claude_max_used_pct
        return peak is not None and peak >= max_pct


@dataclass(frozen=True)
class SpendEntry:
    """One timestamped LLM token/USD spend ledger entry."""

    timestamp: datetime
    model_id: str
    input_tokens: int
    output_tokens: int
    estimated_usd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", require_utc(self.timestamp, "timestamp"))
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_neg_int(self.input_tokens, "input_tokens")
        require_non_neg_int(self.output_tokens, "output_tokens")
        usd = require_finite_float(self.estimated_usd, "estimated_usd")
        if usd < 0.0:
            raise ValueError(f"estimated_usd must be >= 0, got {usd!r}")
        object.__setattr__(self, "estimated_usd", round(usd, 6))

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": format_iso_utc(self.timestamp), "modelId": self.model_id,
            "inputTokens": self.input_tokens, "outputTokens": self.output_tokens,
            "estimatedUsd": self.estimated_usd,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpendEntry:
        return cls(
            parse_iso_utc(data["timestamp"]), data["modelId"],
            data["inputTokens"], data["outputTokens"], data["estimatedUsd"],
        )


@dataclass(frozen=True)
class AuditRecord:
    """One longitudinal flip-rate audit comparison on an unchanged module."""

    timestamp: datetime
    path: str
    model_id: str
    rubric_version: str
    flipped: bool
    max_delta: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", require_utc(self.timestamp, "timestamp"))
        require_rel_path(self.path, "path")
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.rubric_version, "rubric_version", trimmed=True)
        if not isinstance(self.flipped, bool):
            raise ValueError(f"flipped must be a bool, got {self.flipped!r}")
        require_non_neg_int(self.max_delta, "max_delta")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": format_iso_utc(self.timestamp), "path": self.path,
            "modelId": self.model_id, "rubricVersion": self.rubric_version,
            "flipped": self.flipped, "maxDelta": self.max_delta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditRecord:
        return cls(
            parse_iso_utc(data["timestamp"]), data["path"], data["modelId"],
            data["rubricVersion"], data["flipped"], data["maxDelta"],
        )
