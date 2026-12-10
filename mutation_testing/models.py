"""Immutable domain models and JSON codecs for nightly rotating mutation testing.

User docs:
    Import frozen models (`SurvivingMutant`, `MutationCacheKey`, `DiscoveredTarget`,
    `ModuleMutationRecord`) and `compute_mutation_score` from `mutation_testing`.

Maintainer docs:
    Leaf module depending only on `forecast_common.{clock,validation}` (stdlib-only).
    Derived metrics (`total`, `mutation_score_pct`, `cache_key`) are computed via
    properties so invalid or contradictory states cannot exist.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from forecast_common.clock import format_iso_utc, parse_iso_utc
from forecast_common.validation import (
    require_non_empty_str, require_non_neg_int, require_pos_int, validate_sha256_hex,
)

DEFAULT_TIME_BUDGET_MINUTES = 20
DEFAULT_STALE_DAYS = 14
DEFAULT_PER_MUTANT_TIMEOUT_SECONDS = 15.0
MAX_SURVIVORS_PER_MODULE = 10
DEFAULT_TARGET_PACKAGES: tuple[str, ...] = (
    "forecast_data", "forecasting", "forecast_common", "quality",
    "status_page", "code_review", "tools", "mutation_testing",
)
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def validate_git_sha(value: object, field_name: str = "evaluated_sha") -> str:
    """Validate a 40-character lowercase hexadecimal Git commit SHA."""
    if not isinstance(value, str) or not _GIT_SHA_RE.match(value):
        raise ValueError(f"{field_name} must be 40 lowercase hex chars, got {value!r}")
    return value


def compute_mutation_score(killed: int, survived: int, timeout: int) -> float | None:
    """Compute mutation detection score `(killed + timeout) / total * 100`, or `None`."""
    require_non_neg_int(killed, "killed")
    require_non_neg_int(survived, "survived")
    require_non_neg_int(timeout, "timeout")
    total = killed + survived + timeout
    return round(((killed + timeout) / total) * 100.0, 1) if total > 0 else None


@dataclass(frozen=True)
class MutationCacheKey:
    """Content-addressed cache key identifying a module + test suite + tool version."""

    path: str
    module_sha256: str
    test_suite_sha256: str
    tool_version: str

    def __post_init__(self) -> None:
        require_non_empty_str(self.path, "path", trimmed=True)
        validate_sha256_hex(self.module_sha256, "module_sha256")
        validate_sha256_hex(self.test_suite_sha256, "test_suite_sha256")
        require_non_empty_str(self.tool_version, "tool_version", trimmed=True)


@dataclass(frozen=True)
class SurvivingMutant:
    """One surviving mutant with source line, operator name, and compact diff summary."""

    line: int
    operator: str
    summary: str

    def __post_init__(self) -> None:
        require_pos_int(self.line, "line")
        require_non_empty_str(self.operator, "operator", trimmed=True)
        require_non_empty_str(self.summary, "summary", trimmed=True)

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "operator": self.operator, "summary": self.summary}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SurvivingMutant:
        return cls(line=raw["line"], operator=raw["operator"], summary=raw["summary"])


@dataclass(frozen=True)
class DiscoveredTarget:
    """Eligible production module with its mapped test suite and content digests."""

    path: str
    package: str
    sloc: int
    test_suite_dir: str
    pythonpath_entries: tuple[str, ...]
    module_sha256: str
    test_suite_sha256: str

    def __post_init__(self) -> None:
        require_non_empty_str(self.path, "path", trimmed=True)
        require_non_empty_str(self.package, "package", trimmed=True)
        require_pos_int(self.sloc, "sloc")
        require_non_empty_str(self.test_suite_dir, "test_suite_dir", trimmed=True)
        validate_sha256_hex(self.module_sha256, "module_sha256")
        validate_sha256_hex(self.test_suite_sha256, "test_suite_sha256")


@dataclass(frozen=True)
class ModuleMutationRecord:
    """Persisted per-module mutation evaluation record stored in `latest.json`."""

    path: str
    package: str
    evaluated_sha: str
    evaluated_at: datetime
    module_sha256: str
    test_suite_sha256: str
    tool_version: str
    killed: int
    survived: int
    timeout: int
    survivors: tuple[SurvivingMutant, ...]

    def __post_init__(self) -> None:
        require_non_empty_str(self.path, "path", trimmed=True)
        require_non_empty_str(self.package, "package", trimmed=True)
        validate_git_sha(self.evaluated_sha, "evaluated_sha")
        if self.evaluated_at.tzinfo is None:
            raise ValueError("evaluated_at must be timezone-aware")
        validate_sha256_hex(self.module_sha256, "module_sha256")
        validate_sha256_hex(self.test_suite_sha256, "test_suite_sha256")
        require_non_empty_str(self.tool_version, "tool_version", trimmed=True)
        for val, name in ((self.killed, "killed"), (self.survived, "survived"), (self.timeout, "timeout")):
            require_non_neg_int(val, name)
        if len(self.survivors) > MAX_SURVIVORS_PER_MODULE:
            raise ValueError(f"survivors exceeds cap {MAX_SURVIVORS_PER_MODULE}: {len(self.survivors)}")

    @property
    def total(self) -> int:
        return self.killed + self.survived + self.timeout

    @property
    def mutation_score_pct(self) -> float | None:
        return compute_mutation_score(self.killed, self.survived, self.timeout)

    @property
    def cache_key(self) -> MutationCacheKey:
        return MutationCacheKey(self.path, self.module_sha256, self.test_suite_sha256, self.tool_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "package": self.package, "evaluatedSha": self.evaluated_sha,
            "evaluatedAt": format_iso_utc(self.evaluated_at), "moduleSha256": self.module_sha256,
            "testSuiteSha256": self.test_suite_sha256, "toolVersion": self.tool_version,
            "killed": self.killed, "survived": self.survived, "timeout": self.timeout,
            "total": self.total, "mutationScorePct": self.mutation_score_pct,
            "survivors": [s.to_dict() for s in self.survivors],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ModuleMutationRecord:
        raw_survivors = raw.get("survivors", ())
        if not isinstance(raw_survivors, (list, tuple)):
            raise ValueError("survivors must be a list or tuple")
        survivors = tuple(SurvivingMutant.from_dict(item) for item in raw_survivors[:MAX_SURVIVORS_PER_MODULE])
        return cls(
            path=raw["path"], package=raw["package"], evaluated_sha=raw["evaluatedSha"],
            evaluated_at=parse_iso_utc(raw["evaluatedAt"]), module_sha256=raw["moduleSha256"],
            test_suite_sha256=raw["testSuiteSha256"], tool_version=raw["toolVersion"],
            killed=raw["killed"], survived=raw["survived"], timeout=raw["timeout"], survivors=survivors,
        )
