"""Static status-page data pipeline for `wlindley/forecast` (GitHub Pages).

User docs:
    See `status_page/README.md` for CLI usage, schemas, and adding new sections.
    Downstream packages (such as `code_review`) import shared snapshot, git,
    hotspot, and history-store primitives from this public facade.

Maintainer docs:
    Stdlib-only package following a strict one-way module DAG rooted at
    `status_page.models` and `status_page.boundaries`. Never imports
    `status_page.cli` or `status_page.builder` so the DAG remains acyclic.
"""
from __future__ import annotations

from status_page.boundaries.git import GitReader, SubprocessGitReader
from status_page.boundaries.git_history import (
    CommitRecord,
    FileStat,
    GitHistoryReader,
    GitHistorySnapshot,
    SubprocessGitHistoryReader,
)
from status_page.boundaries.ops import (
    AgentRunRecord,
    CodeReviewSpendRecord,
    DeployReleaseSnapshot,
    LiveOpsDataReader,
    OpsDataReader,
    OpsQuotaSnapshot,
    WorkflowRunRecord,
)
from status_page.code_quality_models import HotspotEntry, HotspotsSummary
from status_page.codecs import canonical_json
from status_page.git_metrics import compute_hotspots, count_production_sloc
from status_page.history_store import FileSystemHistoryStore, HistoryStore
from status_page.models import (
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)
from status_page.ops_harness import build_ops_harness_snapshot

__all__ = [
    "AgentRunRecord",
    "CodeReviewSpendRecord",
    "CommitRecord",
    "DeployReleaseSnapshot",
    "FileStat",
    "FileSystemHistoryStore",
    "GitHistoryReader",
    "GitHistorySnapshot",
    "GitMetadata",
    "GitReader",
    "HistoryPoint",
    "HistoryStore",
    "HotspotEntry",
    "HotspotsSummary",
    "LiveOpsDataReader",
    "OpsDataReader",
    "OpsQuotaSnapshot",
    "SectionCategory",
    "SectionSnapshot",
    "SectionStatus",
    "SubprocessGitHistoryReader",
    "SubprocessGitReader",
    "WorkflowRunRecord",
    "build_ops_harness_snapshot",
    "canonical_json",
    "compute_hotspots",
    "count_production_sloc",
]
