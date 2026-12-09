"""Immutable result schemas and camelCase JSON codecs for `quality`.

User docs:
    Import these frozen dataclasses when consuming `quality` reports in Python
    (e.g., Phase 1b `status_page` collectors) or validating emitted JSON.

Maintainer docs:
    Leaf module of the `quality` DAG (stdlib-only). Every model validates
    invariants in `__post_init__`, rejects NaN/Inf/negative counts, and
    exposes symmetric `to_dict()` / `from_dict()` camelCase codecs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_MAX_FUNCTION_SLOC = 30
MAX_TOP_OFFENDERS = 10


class ViolationKind(StrEnum):
    """Canonical conformance violation categories gated by the ratchet."""

    IMPORT_CYCLE = "import_cycle"
    LAYER_VIOLATION = "layer_violation"
    DEEP_IMPORT = "deep_import"
    THIN_ENTRYPOINT = "thin_entrypoint"
    FUNCTION_TOO_LONG = "function_too_long"
    MOCK_IMPORT = "mock_import"
    STRAY_FAKE = "stray_fake"
    FAKE_MISSING_BOUNDARY = "fake_missing_boundary"
    MISSING_DOC_SECTION = "missing_doc_section"


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _req_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _req_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return out


def _req_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class Violation:
    """Single deterministic violation emitted by a conformance analyzer."""

    kind: ViolationKind
    path: str
    symbol: str
    line: int
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ViolationKind):
            raise ValueError(f"Invalid ViolationKind: {self.kind!r}")
        _req_str(self.path, "path")
        _req_str(self.symbol, "symbol")
        _req_int(self.line, "line", minimum=1)
        _req_str(self.detail, "detail")

    @property
    def key(self) -> str:
        """Line-independent ratchet identifier (`<kind>:<path>:<symbol>`)."""
        return f"{self.kind.value}:{self.path}:{self.symbol}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "path": self.path,
            "symbol": self.symbol,
            "line": self.line,
            "detail": self.detail,
            "key": self.key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Violation:
        return cls(
            kind=ViolationKind(str(data["kind"])),
            path=str(data["path"]),
            symbol=str(data["symbol"]),
            line=data["line"],
            detail=str(data["detail"]),
        )


@dataclass(frozen=True)
class PackageExportMetric:
    """Goodhart pincer tracking public export breadth per package `__init__.py`."""

    package: str
    public_export_count: int
    has_explicit_all: bool

    def __post_init__(self) -> None:
        _req_str(self.package, "package")
        _req_int(self.public_export_count, "public_export_count")
        _req_bool(self.has_explicit_all, "has_explicit_all")

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "publicExportCount": self.public_export_count,
            "hasExplicitAll": self.has_explicit_all,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackageExportMetric:
        return cls(str(data["package"]), data["publicExportCount"], data["hasExplicitAll"])


@dataclass(frozen=True)
class DagNode:
    """One discovered production module node in the static import DAG."""

    module: str
    path: str
    package: str
    layer_band: int
    is_package: bool
    is_entrypoint: bool

    def __post_init__(self) -> None:
        _req_str(self.module, "module")
        _req_str(self.path, "path")
        _req_str(self.package, "package")
        _req_int(self.layer_band, "layer_band")
        _req_bool(self.is_package, "is_package")
        _req_bool(self.is_entrypoint, "is_entrypoint")

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "path": self.path,
            "package": self.package,
            "layerBand": self.layer_band,
            "isPackage": self.is_package,
            "isEntrypoint": self.is_entrypoint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DagNode:
        return cls(
            str(data["module"]),
            str(data["path"]),
            str(data["package"]),
            data["layerBand"],
            data["isPackage"],
            data["isEntrypoint"],
        )


@dataclass(frozen=True)
class DagEdge:
    """Directed static import edge annotated with any matching violation kinds."""

    source: str
    target: str
    source_package: str
    target_package: str
    cross_package: bool
    violation_kinds: tuple[ViolationKind, ...] = ()

    def __post_init__(self) -> None:
        _req_str(self.source, "source")
        _req_str(self.target, "target")
        _req_str(self.source_package, "source_package")
        _req_str(self.target_package, "target_package")
        _req_bool(self.cross_package, "cross_package")
        kinds: list[ViolationKind] = []
        for kind in self.violation_kinds:
            if not isinstance(kind, ViolationKind):
                raise ValueError(f"Invalid violation kind on DagEdge: {kind!r}")
            if kind not in kinds:
                kinds.append(kind)
        object.__setattr__(self, "violation_kinds", tuple(sorted(kinds, key=lambda k: k.value)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "sourcePackage": self.source_package,
            "targetPackage": self.target_package,
            "crossPackage": self.cross_package,
            "violationKinds": [k.value for k in self.violation_kinds],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DagEdge:
        kinds = tuple(ViolationKind(str(k)) for k in _req_list(data["violationKinds"], "violationKinds"))
        return cls(
            str(data["source"]),
            str(data["target"]),
            str(data["sourcePackage"]),
            str(data["targetPackage"]),
            data["crossPackage"],
            kinds,
        )


@dataclass(frozen=True)
class DagReport:
    """Module import-graph, cycle, boundary, entrypoint, and export metrics."""

    module_count: int
    edge_count: int
    cycles: tuple[tuple[str, ...], ...]
    package_exports: tuple[PackageExportMetric, ...]
    violations: tuple[Violation, ...]
    nodes: tuple[DagNode, ...] = ()
    edges: tuple[DagEdge, ...] = ()

    def __post_init__(self) -> None:
        _req_int(self.module_count, "module_count")
        _req_int(self.edge_count, "edge_count")
        object.__setattr__(self, "cycles", tuple(tuple(_req_str(m, "cycle_node") for m in c) for c in self.cycles))
        object.__setattr__(self, "package_exports", tuple(self.package_exports))
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))

    def _count(self, kind: ViolationKind) -> int:
        return sum(1 for v in self.violations if v.kind is kind)

    @property
    def cycle_count(self) -> int:
        return len(self.cycles)

    @property
    def layer_violation_count(self) -> int:
        return self._count(ViolationKind.LAYER_VIOLATION)

    @property
    def deep_import_count(self) -> int:
        return self._count(ViolationKind.DEEP_IMPORT)

    @property
    def thin_entrypoint_count(self) -> int:
        return self._count(ViolationKind.THIN_ENTRYPOINT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "moduleCount": self.module_count,
            "edgeCount": self.edge_count,
            "cycleCount": self.cycle_count,
            "layerViolationCount": self.layer_violation_count,
            "deepImportCount": self.deep_import_count,
            "thinEntrypointCount": self.thin_entrypoint_count,
            "cycles": [list(c) for c in self.cycles],
            "packageExports": [p.to_dict() for p in self.package_exports],
            "violations": [v.to_dict() for v in self.violations],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DagReport:
        cycles = tuple(tuple(str(m) for m in _req_list(c, "cycle")) for c in _req_list(data["cycles"], "cycles"))
        exports = tuple(PackageExportMetric.from_dict(p) for p in _req_list(data["packageExports"], "packageExports"))
        violations = tuple(Violation.from_dict(v) for v in _req_list(data["violations"], "violations"))
        nodes = tuple(DagNode.from_dict(n) for n in _req_list(data.get("nodes", []), "nodes"))
        edges = tuple(DagEdge.from_dict(e) for e in _req_list(data.get("edges", []), "edges"))
        return cls(data["moduleCount"], data["edgeCount"], cycles, exports, violations, nodes, edges)


@dataclass(frozen=True)
class FunctionOffender:
    """One function exceeding the SLOC threshold in the top-10 offenders list."""

    path: str
    symbol: str
    line: int
    sloc: int

    def __post_init__(self) -> None:
        _req_str(self.path, "path")
        _req_str(self.symbol, "symbol")
        _req_int(self.line, "line", minimum=1)
        _req_int(self.sloc, "sloc", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "symbol": self.symbol, "line": self.line, "sloc": self.sloc}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FunctionOffender:
        return cls(str(data["path"]), str(data["symbol"]), data["line"], data["sloc"])


@dataclass(frozen=True)
class ModuleDepthMetric:
    """Ousterhout module depth ratio: `implementation_lloc / sum(1 + params)`."""

    path: str
    implementation_lloc: int
    public_symbol_count: int
    public_signature_weight: int
    depth_ratio: float

    def __post_init__(self) -> None:
        _req_str(self.path, "path")
        _req_int(self.implementation_lloc, "implementation_lloc")
        _req_int(self.public_symbol_count, "public_symbol_count")
        _req_int(self.public_signature_weight, "public_signature_weight")
        object.__setattr__(self, "depth_ratio", _req_float(self.depth_ratio, "depth_ratio"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "implementationLloc": self.implementation_lloc,
            "publicSymbolCount": self.public_symbol_count,
            "publicSignatureWeight": self.public_signature_weight,
            "depthRatio": self.depth_ratio,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModuleDepthMetric:
        return cls(
            str(data["path"]),
            data["implementationLloc"],
            data["publicSymbolCount"],
            data["publicSignatureWeight"],
            data["depthRatio"],
        )


@dataclass(frozen=True)
class FunctionDepthReport:
    """Function size tail (>30 SLOC) paired with shallow-ification pincers."""

    max_sloc_limit: int
    total_functions: int
    over_limit_count: int
    top_offenders: tuple[FunctionOffender, ...]
    pass_through_count: int
    median_depth_ratio: float
    module_depths: tuple[ModuleDepthMetric, ...]
    violations: tuple[Violation, ...]

    def __post_init__(self) -> None:
        _req_int(self.max_sloc_limit, "max_sloc_limit", minimum=1)
        _req_int(self.total_functions, "total_functions")
        _req_int(self.over_limit_count, "over_limit_count")
        _req_int(self.pass_through_count, "pass_through_count")
        object.__setattr__(self, "median_depth_ratio", _req_float(self.median_depth_ratio, "median_depth_ratio"))
        offenders = tuple(self.top_offenders)
        if len(offenders) > MAX_TOP_OFFENDERS:
            raise ValueError(f"top_offenders cannot exceed {MAX_TOP_OFFENDERS} items")
        object.__setattr__(self, "top_offenders", offenders)
        object.__setattr__(self, "module_depths", tuple(self.module_depths))
        object.__setattr__(self, "violations", tuple(self.violations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "maxSlocLimit": self.max_sloc_limit,
            "totalFunctions": self.total_functions,
            "overLimitCount": self.over_limit_count,
            "topOffenders": [o.to_dict() for o in self.top_offenders],
            "passThroughCount": self.pass_through_count,
            "medianDepthRatio": self.median_depth_ratio,
            "moduleDepths": [m.to_dict() for m in self.module_depths],
            "violations": [v.to_dict() for v in self.violations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FunctionDepthReport:
        offenders = tuple(FunctionOffender.from_dict(o) for o in _req_list(data["topOffenders"], "topOffenders"))
        depths = tuple(ModuleDepthMetric.from_dict(m) for m in _req_list(data["moduleDepths"], "moduleDepths"))
        violations = tuple(Violation.from_dict(v) for v in _req_list(data["violations"], "violations"))
        return cls(
            data["maxSlocLimit"],
            data["totalFunctions"],
            data["overLimitCount"],
            offenders,
            data["passThroughCount"],
            data["medianDepthRatio"],
            depths,
            violations,
        )


@dataclass(frozen=True)
class TestHygieneReport:
    """Test-double hygiene counts, boundary checks, and Goodhart pincers."""

    test_file_count: int
    test_method_count: int
    mock_usage_count: int
    stray_fake_count: int
    fake_missing_boundary_count: int
    zero_assertion_test_count: int
    private_attr_access_count: int
    violations: tuple[Violation, ...]

    def __post_init__(self) -> None:
        for name in (
            "test_file_count", "test_method_count", "mock_usage_count",
            "stray_fake_count", "fake_missing_boundary_count",
            "zero_assertion_test_count", "private_attr_access_count",
        ):
            _req_int(getattr(self, name), name)
        object.__setattr__(self, "violations", tuple(self.violations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "testFileCount": self.test_file_count, "testMethodCount": self.test_method_count,
            "mockUsageCount": self.mock_usage_count, "strayFakeCount": self.stray_fake_count,
            "fakeMissingBoundaryCount": self.fake_missing_boundary_count,
            "zeroAssertionTestCount": self.zero_assertion_test_count,
            "privateAttrAccessCount": self.private_attr_access_count,
            "violations": [v.to_dict() for v in self.violations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TestHygieneReport:
        violations = tuple(Violation.from_dict(v) for v in _req_list(data["violations"], "violations"))
        return cls(
            data["testFileCount"], data["testMethodCount"], data["mockUsageCount"],
            data["strayFakeCount"], data["fakeMissingBoundaryCount"],
            data["zeroAssertionTestCount"], data["privateAttrAccessCount"], violations,
        )


@dataclass(frozen=True)
class DocsReport:
    """Per-module User/Consumer and Maintainer docstring coverage report."""

    module_count: int
    documented_count: int
    missing_user_count: int
    missing_maintainer_count: int
    violations: tuple[Violation, ...]

    def __post_init__(self) -> None:
        _req_int(self.module_count, "module_count")
        _req_int(self.documented_count, "documented_count")
        _req_int(self.missing_user_count, "missing_user_count")
        _req_int(self.missing_maintainer_count, "missing_maintainer_count")
        if self.documented_count > self.module_count:
            raise ValueError("documented_count cannot exceed module_count")
        object.__setattr__(self, "violations", tuple(self.violations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "moduleCount": self.module_count,
            "documentedCount": self.documented_count,
            "missingUserCount": self.missing_user_count,
            "missingMaintainerCount": self.missing_maintainer_count,
            "violations": [v.to_dict() for v in self.violations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocsReport:
        violations = tuple(Violation.from_dict(v) for v in _req_list(data["violations"], "violations"))
        return cls(
            data["moduleCount"], data["documentedCount"],
            data["missingUserCount"], data["missingMaintainerCount"], violations,
        )


@dataclass(frozen=True)
class RatchetResult:
    """Strict ratchet gate output: new, allowlisted, and stale entries."""

    new_violations: tuple[Violation, ...]
    allowlisted_violations: tuple[Violation, ...]
    stale_allowlist_entries: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "new_violations", tuple(self.new_violations))
        object.__setattr__(self, "allowlisted_violations", tuple(self.allowlisted_violations))
        stale = tuple(_req_str(k, "stale_allowlist_entry") for k in self.stale_allowlist_entries)
        object.__setattr__(self, "stale_allowlist_entries", stale)

    @property
    def passed(self) -> bool:
        return not self.new_violations and not self.stale_allowlist_entries

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "newViolations": [v.to_dict() for v in self.new_violations],
            "allowlistedViolations": [v.to_dict() for v in self.allowlisted_violations],
            "staleAllowlistEntries": list(self.stale_allowlist_entries),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RatchetResult:
        new = tuple(Violation.from_dict(v) for v in _req_list(data["newViolations"], "newViolations"))
        allowed = tuple(Violation.from_dict(v) for v in _req_list(data["allowlistedViolations"], "allowlistedViolations"))
        stale = tuple(str(k) for k in _req_list(data["staleAllowlistEntries"], "staleAllowlistEntries"))
        return cls(new, allowed, stale)


@dataclass(frozen=True)
class QualityReport:
    """Top-level deterministic conformance report shared with Phase 1b."""

    dag: DagReport
    fn_depth: FunctionDepthReport
    tests: TestHygieneReport
    docs: DocsReport
    ratchet: RatchetResult
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req_int(self.schema_version, "schema_version", minimum=1)

    @property
    def all_violations(self) -> tuple[Violation, ...]:
        combined = (*self.dag.violations, *self.fn_depth.violations, *self.tests.violations, *self.docs.violations)
        return tuple(sorted(combined, key=lambda v: (v.kind.value, v.path, v.symbol, v.line)))

    @property
    def passed(self) -> bool:
        return self.ratchet.passed

    def summary_metrics(self) -> dict[str, int | float]:
        """Flat scalar metrics dictionary designed for Phase 1b time-series history."""
        return {
            "cycleCount": self.dag.cycle_count, "layerViolationCount": self.dag.layer_violation_count,
            "deepImportCount": self.dag.deep_import_count, "thinEntrypointCount": self.dag.thin_entrypoint_count,
            "overLimitFunctionCount": self.fn_depth.over_limit_count,
            "passThroughCount": self.fn_depth.pass_through_count,
            "medianDepthRatio": self.fn_depth.median_depth_ratio,
            "mockUsageCount": self.tests.mock_usage_count, "strayFakeCount": self.tests.stray_fake_count,
            "fakeMissingBoundaryCount": self.tests.fake_missing_boundary_count,
            "zeroAssertionTestCount": self.tests.zero_assertion_test_count,
            "privateAttrAccessCount": self.tests.private_attr_access_count,
            "documentedModuleCount": self.docs.documented_count, "totalModuleCount": self.docs.module_count,
            "newViolationCount": len(self.ratchet.new_violations),
            "allowlistedViolationCount": len(self.ratchet.allowlisted_violations),
            "staleAllowlistCount": len(self.ratchet.stale_allowlist_entries),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version, "passed": self.passed,
            "summaryMetrics": self.summary_metrics(), "dag": self.dag.to_dict(),
            "fnDepth": self.fn_depth.to_dict(), "tests": self.tests.to_dict(),
            "docs": self.docs.to_dict(), "ratchet": self.ratchet.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QualityReport:
        return cls(
            dag=DagReport.from_dict(data["dag"]),
            fn_depth=FunctionDepthReport.from_dict(data["fnDepth"]),
            tests=TestHygieneReport.from_dict(data["tests"]),
            docs=DocsReport.from_dict(data["docs"]),
            ratchet=RatchetResult.from_dict(data["ratchet"]),
            schema_version=data["schemaVersion"],
        )
