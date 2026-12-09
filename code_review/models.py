"""Frozen domain models and camelCase JSON codecs for `code_review`.

User docs:
    Import immutable review models (`Finding`, `DimensionScore`, `ModuleReview`,
    `CacheKey`, `QuotaUsage`, `TokenUsage`) and default policy constants from
    `code_review` (public facade) or `code_review.models`.

Maintainer docs:
    Depends on `code_review.proxies`, `code_review.telemetry`, and
    `forecast_common` (stdlib-only). Every dataclass validates invariants in
    `__post_init__` so invalid states are unrepresentable.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from code_review.proxies import D1Proxy, D2Proxy, D3Proxy, D4Proxy, ModuleProxies, require_rel_path
from code_review.telemetry import AuditRecord, QuotaUsage, SpendEntry, TokenUsage
from forecast_common.clock import format_iso_utc, parse_iso_utc, require_utc
from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int

DIMENSION_IDS: tuple[str, ...] = (
    "d1_module_depth", "d2_cohesion_stamina", "d3_test_discipline", "d4_interface_ergonomics",
)
STRUCTURE_DIMENSIONS: tuple[str, ...] = ("d1_module_depth", "d2_cohesion_stamina", "d4_interface_ergonomics")
TEST_DIMENSIONS: tuple[str, ...] = ("d3_test_discipline",)
DEFAULT_MODEL_CHAIN: tuple[str, ...] = (
    "claude-opus-5-5-medium", "claude-sonnet-5-5-medium", "gemini-4-neon-medium",
)
DEFAULT_MAX_CLAUDE_QUOTA_PCT: float = 75.0
DEFAULT_MONTHLY_BUDGET_USD: float = 25.0
DEFAULT_MIN_MODULE_SLOC: int = 50
DEFAULT_MAX_UNITS: int = 8
DEFAULT_AUDIT_UNITS: int = 1
MAX_FINDINGS_PER_DIMENSION: int = 3


class Polarity(StrEnum):
    """Whether a cited code finding represents a strength or a concern."""

    STRENGTH = "strength"
    CONCERN = "concern"


@dataclass(frozen=True)
class Finding:
    """One grounded, verbatim code citation supporting a dimension anchor level."""

    path: str
    start_line: int
    end_line: int
    quote: str
    claim: str
    polarity: Polarity

    def __post_init__(self) -> None:
        require_rel_path(self.path, "path")
        require_pos_int(self.start_line, "start_line")
        require_pos_int(self.end_line, "end_line")
        if self.end_line < self.start_line:
            raise ValueError(f"end_line ({self.end_line}) must be >= start_line ({self.start_line})")
        require_non_empty_str(self.quote, "quote")
        require_non_empty_str(self.claim, "claim")
        if not isinstance(self.polarity, Polarity):
            raise ValueError(f"Invalid polarity: {self.polarity!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "startLine": self.start_line, "endLine": self.end_line,
            "quote": self.quote, "claim": self.claim, "polarity": self.polarity.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Finding:
        return cls(data["path"], data["startLine"], data["endLine"], data["quote"], data["claim"], Polarity(data["polarity"]))


@dataclass(frozen=True)
class DimensionScore:
    """Ordinal 1–5 anchor level (or `None` when Untested) plus <=3 grounded findings."""

    level: int | None
    anchor_label: str
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.anchor_label, "anchor_label", trimmed=True)
        if self.level is not None and (isinstance(self.level, bool) or not isinstance(self.level, int) or not (1 <= self.level <= 5)):
            raise ValueError(f"level must be an integer in 1..5 or None, got {self.level!r}")
        items = tuple(self.findings)
        if len(items) > MAX_FINDINGS_PER_DIMENSION:
            raise ValueError(f"findings cannot exceed {MAX_FINDINGS_PER_DIMENSION} items")
        object.__setattr__(self, "findings", items)

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "anchorLabel": self.anchor_label, "findings": [f.to_dict() for f in self.findings]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DimensionScore:
        raw = data.get("findings", [])
        if not isinstance(raw, list):
            raise ValueError("findings must be a list")
        return cls(data.get("level"), data["anchorLabel"], tuple(Finding.from_dict(item) for item in raw))


@dataclass(frozen=True)
class CacheKey:
    """5-tuple content-hash cache key ensuring zero churn on unchanged code."""

    unit_hash: str
    callers_hash: str
    rubric_version: str
    prompt_hash: str
    model_id: str

    def __post_init__(self) -> None:
        for name in ("unit_hash", "callers_hash", "rubric_version", "prompt_hash", "model_id"):
            require_non_empty_str(getattr(self, name), name, trimmed=True)

    def to_dict(self) -> dict[str, str]:
        return {
            "unitHash": self.unit_hash, "callersHash": self.callers_hash,
            "rubricVersion": self.rubric_version, "promptHash": self.prompt_hash, "modelId": self.model_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CacheKey:
        return cls(data["unitHash"], data["callersHash"], data["rubricVersion"], data["promptHash"], data["modelId"])


@dataclass(frozen=True)
class ModuleReview:
    """Complete qualitative evaluation row for one eligible production Python module."""

    path: str
    package: str
    evaluated_sha: str
    evaluated_at: datetime
    model_id: str
    rubric_version: str
    hotspot_rank: float
    sloc: int
    scores: Mapping[str, DimensionScore]
    proxies: ModuleProxies

    def __post_init__(self) -> None:
        require_rel_path(self.path, "path")
        for name in ("package", "evaluated_sha", "model_id", "rubric_version"):
            require_non_empty_str(getattr(self, name), name, trimmed=True)
        object.__setattr__(self, "evaluated_at", require_utc(self.evaluated_at, "evaluated_at"))
        object.__setattr__(self, "hotspot_rank", round(max(0.0, require_finite_float(self.hotspot_rank, "hotspot_rank")), 4))
        require_pos_int(self.sloc, "sloc")
        if tuple(sorted(self.scores)) != tuple(sorted(DIMENSION_IDS)):
            raise ValueError(f"scores must contain exact keys {DIMENSION_IDS}")
        object.__setattr__(self, "scores", MappingProxyType({k: self.scores[k] for k in DIMENSION_IDS}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "package": self.package, "evaluatedSha": self.evaluated_sha,
            "evaluatedAt": format_iso_utc(self.evaluated_at), "modelId": self.model_id,
            "rubricVersion": self.rubric_version, "hotspotRank": self.hotspot_rank, "sloc": self.sloc,
            "scores": {k: self.scores[k].to_dict() for k in DIMENSION_IDS}, "proxies": self.proxies.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModuleReview:
        raw_scores = data["scores"]
        if not isinstance(raw_scores, Mapping):
            raise ValueError("scores must be a mapping")
        return cls(
            data["path"], data["package"], data["evaluatedSha"], parse_iso_utc(data["evaluatedAt"]),
            data["modelId"], data["rubricVersion"], data["hotspotRank"], data["sloc"],
            {k: DimensionScore.from_dict(raw_scores[k]) for k in DIMENSION_IDS}, ModuleProxies.from_dict(data["proxies"]),
        )


__all__ = [
    "AuditRecord", "CacheKey", "D1Proxy", "D2Proxy", "D3Proxy", "D4Proxy", "DEFAULT_AUDIT_UNITS",
    "DEFAULT_MAX_CLAUDE_QUOTA_PCT", "DEFAULT_MAX_UNITS", "DEFAULT_MIN_MODULE_SLOC", "DEFAULT_MODEL_CHAIN",
    "DEFAULT_MONTHLY_BUDGET_USD", "DIMENSION_IDS", "DimensionScore", "Finding", "MAX_FINDINGS_PER_DIMENSION",
    "ModuleProxies", "ModuleReview", "Polarity", "QuotaUsage", "STRUCTURE_DIMENSIONS", "SpendEntry",
    "TEST_DIMENSIONS", "TokenUsage",
]
