"""Immutable published models and JSON codecs for the `code_quality` section.

User docs:
    Defines the frozen summary dataclasses emitted inside
    `data/sections/code_quality.json` by `CodeQualityCollector` and
    `status_page.git_metrics`. Every model serializes to camelCase matching
    `site/src/data/types.ts`.

Maintainer docs:
    Depends only on `status_page.codecs` (stdlib-only). Derived values such as
    `ToolVersions.version_tag` are computed via properties from a single source
    of truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from status_page.codecs import require_non_empty_str


def _nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be an int >= 0")
    return val


def _finite_nonneg(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(val)


@dataclass(frozen=True)
class ToolVersions:
    """Ruler/tool version metadata used to annotate history trend transitions."""

    quality_schema_version: int
    layers_config_hash: str
    python_version: str
    coverage_version: str | None

    def __post_init__(self) -> None:
        _nonneg_int(self.quality_schema_version, "quality_schema_version")
        require_non_empty_str(self.layers_config_hash, "layers_config_hash")
        require_non_empty_str(self.python_version, "python_version")

    @property
    def version_tag(self) -> str:
        cov = self.coverage_version or "none"
        return f"q{self.quality_schema_version}-py{self.python_version}-cov{cov}-{self.layers_config_hash[:8]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualitySchemaVersion": self.quality_schema_version,
            "layersConfigHash": self.layers_config_hash,
            "pythonVersion": self.python_version,
            "coverageVersion": self.coverage_version,
            "versionTag": self.version_tag,
        }


@dataclass(frozen=True)
class PackageCoverageSummary:
    """Aggregated branch coverage for one `LayerContract` package."""

    package: str
    branch_coverage_pct: float
    covered_lines: int
    total_lines: int
    covered_branches: int
    total_branches: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package, "branchCoveragePct": round(self.branch_coverage_pct, 2),
            "coveredLines": self.covered_lines, "totalLines": self.total_lines,
            "coveredBranches": self.covered_branches, "totalBranches": self.total_branches,
        }


@dataclass(frozen=True)
class DiffCoverageSummary:
    """Per-merge diff branch coverage summary (report-only in Phase 1b)."""

    available: bool
    reason: str | None
    commit_sha: str | None
    commit_short_sha: str | None
    commit_subject: str | None
    is_merge_commit: bool
    changed_executable_lines: int
    covered_changed_lines: int
    changed_branches: int
    covered_changed_branches: int
    diff_branch_coverage_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available, "reason": self.reason,
            "commitSha": self.commit_sha, "commitShortSha": self.commit_short_sha,
            "commitSubject": self.commit_subject, "isMergeCommit": self.is_merge_commit,
            "changedExecutableLines": self.changed_executable_lines,
            "coveredChangedLines": self.covered_changed_lines,
            "changedBranches": self.changed_branches,
            "coveredChangedBranches": self.covered_changed_branches,
            "diffBranchCoveragePct": self.diff_branch_coverage_pct,
        }


@dataclass(frozen=True)
class CommitHygieneSummary:
    """Rolling 7-day commit-size hygiene summary (report-only, never gated)."""

    window_days: int
    available_history_days: float
    is_shallow: bool
    commit_count: int
    under_limit_count: int
    pct_under_limit: float | None
    limit_loc: int
    p90_loc: int | None
    max_loc: int | None

    def __post_init__(self) -> None:
        _finite_nonneg(self.available_history_days, "available_history_days")
        _nonneg_int(self.commit_count, "commit_count")
        _nonneg_int(self.under_limit_count, "under_limit_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "windowDays": self.window_days, "availableHistoryDays": round(self.available_history_days, 2),
            "isShallow": self.is_shallow, "commitCount": self.commit_count,
            "underLimitCount": self.under_limit_count, "pctUnderLimit": self.pct_under_limit,
            "limitLoc": self.limit_loc, "p90Loc": self.p90_loc, "maxLoc": self.max_loc,
        }


@dataclass(frozen=True)
class HotspotEntry:
    """One file in the Top-15 Tornhill behavioral hotspot table."""

    path: str
    package: str
    sloc: int
    revisions: int
    weighted_revisions: float
    added_lines: int
    deleted_lines: int
    relative_churn: float
    hotspot_rank: float
    branch_coverage_pct: float | None
    weakly_tested: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "package": self.package, "sloc": self.sloc,
            "revisions": self.revisions, "weightedRevisions": round(self.weighted_revisions, 3),
            "addedLines": self.added_lines, "deletedLines": self.deleted_lines,
            "relativeChurn": round(self.relative_churn, 3), "hotspotRank": round(self.hotspot_rank, 4),
            "branchCoveragePct": self.branch_coverage_pct, "weaklyTested": self.weakly_tested,
        }


@dataclass(frozen=True)
class HotspotsSummary:
    """Top-15 Tornhill behavioral hotspots payload section."""

    window_days: float
    max_window_days: int
    half_life_days: int
    is_shallow: bool
    total_files_analyzed: int
    entries: tuple[HotspotEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "windowDays": round(self.window_days, 2), "maxWindowDays": self.max_window_days,
            "halfLifeDays": self.half_life_days, "isShallow": self.is_shallow,
            "totalFilesAnalyzed": self.total_files_analyzed,
            "entries": [entry.to_dict() for entry in self.entries],
        }
