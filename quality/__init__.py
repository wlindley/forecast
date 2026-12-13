from __future__ import annotations

from quality.contract import AllowlistContract, LayerContract, load_allowlist, load_layer_contract
from quality.discovery import DiscoveredFile, DiscoveredRepo, discover_repo
from quality.runner import default_contract_paths, run_quality_analysis
from quality.schema import (
    DEFAULT_MAX_FUNCTION_SLOC,
    SCHEMA_VERSION,
    DagEdge,
    DagNode,
    FunctionOffender,
    ModuleDepthMetric,
    QualityReport,
    RatchetResult,
    Violation,
    ViolationKind,
)

__all__ = [
    "AllowlistContract",
    "DEFAULT_MAX_FUNCTION_SLOC",
    "DagEdge",
    "DagNode",
    "DiscoveredFile",
    "DiscoveredRepo",
    "FunctionOffender",
    "LayerContract",
    "ModuleDepthMetric",
    "QualityReport",
    "RatchetResult",
    "SCHEMA_VERSION",
    "Violation",
    "ViolationKind",
    "default_contract_paths",
    "discover_repo",
    "load_allowlist",
    "load_layer_contract",
    "run_quality_analysis",
]
