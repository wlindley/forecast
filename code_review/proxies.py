"""Deterministic proxy dataclasses paired with qualitative dimensions D1–D4.

User docs:
    Import `D1Proxy`, `D2Proxy`, `D3Proxy`, `D4Proxy`, and `ModuleProxies` to
    inspect deterministic metrics attached alongside LLM qualitative scores.

Maintainer docs:
    Leaf module depending only on `forecast_common.validation` (stdlib-only).
    Computed independently from the LLM judge and attached after scoring so
    proxy-vs-LLM comparisons on the status page remain uncontaminated.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)


def require_rel_path(value: object, field: str) -> str:
    """Validate a safe repo-relative POSIX path without traversal segments."""
    path = require_non_empty_str(value, field, trimmed=True)
    if path.startswith("/") or "\\" in path or ".." in path.split("/"):
        raise ValueError(f"{field} must be a safe repo-relative POSIX path, got {path!r}")
    return path


def require_pct_or_none(value: object, field: str) -> float | None:
    """Validate an optional percentage within `[0.0, 100.0]`."""
    if value is None:
        return None
    pct = require_finite_float(value, field)
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"{field} must be within [0, 100], got {pct!r}")
    return round(pct, 1)


@dataclass(frozen=True)
class D1Proxy:
    """Deterministic proxies paired with D1 (Module Depth & Information Hiding)."""

    depth_ratio: float
    public_symbol_count: int
    pass_through_count: int
    boundary_violation_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "depth_ratio", round(max(0.0, require_finite_float(self.depth_ratio, "depth_ratio")), 2))
        require_non_neg_int(self.public_symbol_count, "public_symbol_count")
        require_non_neg_int(self.pass_through_count, "pass_through_count")
        require_non_neg_int(self.boundary_violation_count, "boundary_violation_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "depthRatio": self.depth_ratio, "publicSymbolCount": self.public_symbol_count,
            "passThroughCount": self.pass_through_count, "boundaryViolationCount": self.boundary_violation_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> D1Proxy:
        return cls(data["depthRatio"], data["publicSymbolCount"], data["passThroughCount"], data["boundaryViolationCount"])


@dataclass(frozen=True)
class D2Proxy:
    """Deterministic proxies paired with D2 (Cohesion, Change Locality & Stamina)."""

    sloc: int
    hotspot_rank: float
    weighted_revisions: float
    relative_churn: float
    over_limit_function_count: int

    def __post_init__(self) -> None:
        require_non_neg_int(self.sloc, "sloc")
        object.__setattr__(self, "hotspot_rank", round(max(0.0, require_finite_float(self.hotspot_rank, "hotspot_rank")), 4))
        object.__setattr__(self, "weighted_revisions", round(max(0.0, require_finite_float(self.weighted_revisions, "weighted_revisions")), 2))
        object.__setattr__(self, "relative_churn", round(max(0.0, require_finite_float(self.relative_churn, "relative_churn")), 2))
        require_non_neg_int(self.over_limit_function_count, "over_limit_function_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sloc": self.sloc, "hotspotRank": self.hotspot_rank,
            "weightedRevisions": self.weighted_revisions, "relativeChurn": self.relative_churn,
            "overLimitFunctionCount": self.over_limit_function_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> D2Proxy:
        return cls(data["sloc"], data["hotspotRank"], data["weightedRevisions"], data["relativeChurn"], data["overLimitFunctionCount"])


@dataclass(frozen=True)
class D3Proxy:
    """Deterministic proxies paired with D3 (Test Meaningfulness & Boundary Discipline)."""

    test_path: str | None
    test_method_count: int
    branch_coverage_pct: float | None
    test_hygiene_violation_count: int
    zero_assertion_test_count: int
    private_attr_access_count: int

    def __post_init__(self) -> None:
        if self.test_path is not None:
            require_rel_path(self.test_path, "test_path")
        require_non_neg_int(self.test_method_count, "test_method_count")
        object.__setattr__(self, "branch_coverage_pct", require_pct_or_none(self.branch_coverage_pct, "branch_coverage_pct"))
        require_non_neg_int(self.test_hygiene_violation_count, "test_hygiene_violation_count")
        require_non_neg_int(self.zero_assertion_test_count, "zero_assertion_test_count")
        require_non_neg_int(self.private_attr_access_count, "private_attr_access_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "testPath": self.test_path, "testMethodCount": self.test_method_count,
            "branchCoveragePct": self.branch_coverage_pct,
            "testHygieneViolationCount": self.test_hygiene_violation_count,
            "zeroAssertionTestCount": self.zero_assertion_test_count,
            "privateAttrAccessCount": self.private_attr_access_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> D3Proxy:
        return cls(
            data.get("testPath"), data["testMethodCount"], data.get("branchCoveragePct"),
            data["testHygieneViolationCount"], data["zeroAssertionTestCount"], data["privateAttrAccessCount"],
        )


@dataclass(frozen=True)
class D4Proxy:
    """Deterministic proxies paired with D4 (Interface Ergonomics & Invalid-State Prevention)."""

    public_signature_weight: int
    frozen_dataclass_count: int
    enum_count: int
    typed_public_ratio: float
    has_explicit_all: bool

    def __post_init__(self) -> None:
        require_non_neg_int(self.public_signature_weight, "public_signature_weight")
        require_non_neg_int(self.frozen_dataclass_count, "frozen_dataclass_count")
        require_non_neg_int(self.enum_count, "enum_count")
        ratio = require_finite_float(self.typed_public_ratio, "typed_public_ratio")
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"typed_public_ratio must be in [0, 1], got {ratio!r}")
        object.__setattr__(self, "typed_public_ratio", round(ratio, 3))
        if not isinstance(self.has_explicit_all, bool):
            raise ValueError(f"has_explicit_all must be a bool, got {self.has_explicit_all!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "publicSignatureWeight": self.public_signature_weight,
            "frozenDataclassCount": self.frozen_dataclass_count, "enumCount": self.enum_count,
            "typedPublicRatio": self.typed_public_ratio, "hasExplicitAll": self.has_explicit_all,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> D4Proxy:
        return cls(
            data["publicSignatureWeight"], data["frozenDataclassCount"], data["enumCount"],
            data["typedPublicRatio"], data["hasExplicitAll"],
        )


@dataclass(frozen=True)
class ModuleProxies:
    """All four deterministic proxy bundles attached after LLM scoring."""

    d1: D1Proxy
    d2: D2Proxy
    d3: D3Proxy
    d4: D4Proxy

    def to_dict(self) -> dict[str, Any]:
        return {"d1": self.d1.to_dict(), "d2": self.d2.to_dict(), "d3": self.d3.to_dict(), "d4": self.d4.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModuleProxies:
        return cls(
            D1Proxy.from_dict(data["d1"]), D2Proxy.from_dict(data["d2"]),
            D3Proxy.from_dict(data["d3"]), D4Proxy.from_dict(data["d4"]),
        )
