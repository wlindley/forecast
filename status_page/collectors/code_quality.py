"""In-CI `CodeQualityCollector` publishing conformance, DAG, coverage, and hotspots.

User docs:
    Registered in `status_page.registry.create_default_registry()` as the live
    `in_ci` collector for `code_quality` (`data/sections/code_quality.json`),
    appending tool-version-annotated history points to `HistoryStore`.

Maintainer docs:
    Depends on the public `quality` facade (`quality/__init__.py` only—zero
    deep imports), `status_page.boundaries.{git_history,test_runner}`,
    `status_page.code_quality_models`, `status_page.coverage_metrics`, and
    `status_page.git_metrics`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

from forecast_common.clock import format_iso_utc
from forecast_common.validation import require_non_empty_str
from quality import (
    SCHEMA_VERSION as QUALITY_SCHEMA_VERSION, LayerContract, QualityReport, ViolationKind,
    default_contract_paths, load_allowlist, load_layer_contract, run_quality_analysis,
)
from status_page.boundaries.git_history import GitHistoryReader, SubprocessGitHistoryReader
from status_page.boundaries.test_runner import (
    FileCoverageData, SubprocessTestSuiteRunner, TestRunSnapshot, TestSuiteRunner,
)
from status_page.code_quality_models import (
    CommitHygieneSummary, DiffCoverageSummary, MutationSummary, ToolVersions,
)
from status_page.codecs import canonical_json
from status_page.collectors.base import CollectionContext, CollectionResult, SectionCollector, SectionDescriptor
from status_page.coverage_metrics import aggregate_package_coverage, compute_diff_coverage
from status_page.git_metrics import compute_commit_hygiene, compute_hotspots
from status_page.models import HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus
from status_page.mutation_reader import load_mutation_summary

DEFAULT_CODE_QUALITY_FRESHNESS_SECONDS = 36 * 3600
_HOTSPOT_WINDOW_DAYS = 90
_HISTORY_SUMMARY_KEYS: tuple[str, ...] = (
    "newViolationCount", "staleAllowlistCount", "cycleCount", "layerViolationCount",
    "deepImportCount", "thinEntrypointCount", "overLimitFunctionCount", "passThroughCount",
    "medianDepthRatio", "mockUsageCount", "strayFakeCount", "fakeMissingBoundaryCount",
    "zeroAssertionTestCount", "privateAttrAccessCount", "documentedModuleCount", "totalModuleCount",
)


def _layers_config_hash(layers_path: Path) -> str:
    return hashlib.sha256(canonical_json(json.loads(layers_path.read_text(encoding="utf-8"))).encode("utf-8")).hexdigest()[:12]


def _coverage_package_roots(
    repo_dir: Path, contract: LayerContract, coverage_files: Sequence[FileCoverageData]
) -> tuple[tuple[str, str], ...]:
    """Return declared package roots plus any top-level Python packages seen in coverage."""
    roots: list[tuple[str, str]] = [(pkg.name, pkg.root) for pkg in contract.packages]
    known_roots = {root for _name, root in roots}
    for fc in coverage_files:
        top = fc.path.split("/", 1)[0] if "/" in fc.path else ""
        if not top or top.startswith(".") or top in known_roots:
            continue
        if any(fc.path == r or fc.path.startswith(r + "/") for r in known_roots):
            continue
        # Include real top-level packages (e.g. forecast_common before layers.json lists it).
        if (repo_dir / top / "__init__.py").is_file():
            roots.append((top, top))
            known_roots.add(top)
    return tuple(roots)


def _build_conformance_payload(report: QualityReport, allowlist_size: int) -> dict[str, Any]:
    counts = {kind.value: 0 for kind in ViolationKind}
    for v in report.all_violations:
        counts[v.kind.value] += 1
    fn, t, d = report.fn_depth, report.tests, report.docs
    return {
        "passed": report.passed, "violationCounts": counts, "allowlistSize": allowlist_size,
        "newViolationCount": len(report.ratchet.new_violations),
        "staleAllowlistCount": len(report.ratchet.stale_allowlist_entries),
        "maxSlocLimit": fn.max_sloc_limit, "totalFunctions": fn.total_functions,
        "overLimitFunctionCount": fn.over_limit_count,
        "topOffenders": [o.to_dict() for o in fn.top_offenders],
        "moduleDepth": {
            "passThroughCount": fn.pass_through_count, "medianDepthRatio": fn.median_depth_ratio,
            "packageExports": [p.to_dict() for p in report.dag.package_exports],
        },
        "testHygiene": {
            "testFileCount": t.test_file_count, "testMethodCount": t.test_method_count,
            "mockUsageCount": t.mock_usage_count, "strayFakeCount": t.stray_fake_count,
            "fakeMissingBoundaryCount": t.fake_missing_boundary_count,
            "zeroAssertionTestCount": t.zero_assertion_test_count, "privateAttrAccessCount": t.private_attr_access_count,
        },
        "docs": {
            "moduleCount": d.module_count, "documentedCount": d.documented_count,
            "missingUserCount": d.missing_user_count, "missingMaintainerCount": d.missing_maintainer_count,
        },
    }


def _build_dag_payload(report: QualityReport, contract: LayerContract) -> dict[str, Any]:
    bands = contract.layer_bands()
    mod_counts: dict[str, int] = {pkg.name: 0 for pkg in contract.packages}
    for node in report.dag.nodes:
        mod_counts[node.package] = mod_counts.get(node.package, 0) + 1
    packages = [
        {
            "name": pkg.name, "layerBand": bands[pkg.name],
            "moduleCount": mod_counts[pkg.name], "allowedDependencies": list(pkg.allowed_dependencies),
        }
        for pkg in sorted(contract.packages, key=lambda p: (bands[p.name], p.name))
    ]
    return {"packages": packages, "nodes": [n.to_dict() for n in report.dag.nodes], "edges": [e.to_dict() for e in report.dag.edges]}


def _build_coverage_payload(
    test_run: TestRunSnapshot, package_roots: tuple[tuple[str, str], ...], diff_cov: DiffCoverageSummary
) -> tuple[dict[str, Any], float | None]:
    pkg_covs = aggregate_package_coverage(test_run.coverage_files, package_roots) if test_run.coverage_available else ()
    tot_s = sum(fc.num_statements for fc in test_run.coverage_files)
    cov_s = sum(fc.covered_lines for fc in test_run.coverage_files)
    tot_b = sum(fc.num_branches for fc in test_run.coverage_files)
    cov_b = sum(fc.covered_branches for fc in test_run.coverage_files)
    denom = tot_s + tot_b
    overall = round(((cov_s + cov_b) / denom) * 100.0, 2) if (test_run.coverage_available and denom > 0) else None
    return {
        "available": test_run.coverage_available, "reason": test_run.coverage_reason,
        "overallBranchCoveragePct": overall, "totalStatements": tot_s, "coveredStatements": cov_s,
        "totalBranches": tot_b, "coveredBranches": cov_b,
        "packages": [p.to_dict() for p in pkg_covs], "diffCoverage": diff_cov.to_dict(),
    }, overall


def _build_history_point(
    context: CollectionContext, tools: ToolVersions, report: QualityReport, allowlist_size: int,
    overall_cov: float | None, diff_cov: DiffCoverageSummary, test_run: TestRunSnapshot,
    hygiene: CommitHygieneSummary, mutation: MutationSummary,
) -> HistoryPoint:
    point_id = f"{format_iso_utc(context.generated_at)}-{context.git.short_sha}-{context.trigger}"
    summary = report.summary_metrics()
    mut_tool = f"{mutation.tool_name}:{mutation.tool_version}" if (mutation.available and mutation.tool_name and mutation.tool_version) else None
    metrics: dict[str, Any] = {
        "gitShortSha": context.git.short_sha, "trigger": context.trigger,
        "toolVersionTag": tools.version_tag, "layersConfigHash": tools.layers_config_hash,
        "pythonVersion": tools.python_version, "coverageVersion": tools.coverage_version,
        "qualitySchemaVersion": tools.quality_schema_version, "allowlistSize": allowlist_size,
        **{k: summary[k] for k in _HISTORY_SUMMARY_KEYS},
        "overallBranchCoveragePct": overall_cov, "diffBranchCoveragePct": diff_cov.diff_branch_coverage_pct,
        "totalTests": test_run.total_tests if test_run.available else None,
        "totalTestDurationSeconds": round(test_run.total_duration_seconds, 3) if test_run.available else None,
        "commitHygienePctUnder200": hygiene.pct_under_limit, "commitHygieneP90": hygiene.p90_loc,
        "overallMutationScorePct": mutation.overall_mutation_score_pct,
        "mutationMeasuredModules": mutation.measured_module_count if mutation.available else None,
        "mutationTotalSurvivors": mutation.total_survived if mutation.available else None,
        "mutationToolVersion": mut_tool,
    }
    return HistoryPoint(point_id=point_id, timestamp=context.generated_at, metrics=metrics)


def _build_test_speed_payload(test_run: TestRunSnapshot) -> dict[str, Any]:
    return {
        "available": test_run.available, "reason": test_run.reason, "totalTests": test_run.total_tests,
        "totalDurationSeconds": round(test_run.total_duration_seconds, 3),
        "allPassed": test_run.all_passed, "suites": [s.to_dict() for s in test_run.suites],
    }


def _format_summary(report: QualityReport, allowlist_size: int, overall_cov: float | None) -> str:
    cov_txt = f"{overall_cov:.1f}% branch cov" if overall_cov is not None else "coverage n/a"
    return f"Conformance {'pass' if report.passed else 'fail'} · {allowlist_size} allowlisted · {report.fn_depth.over_limit_count} >30 SLOC · {cov_txt}"


class CodeQualityCollector(SectionCollector):
    """In-CI collector for the `code_quality` status-page section."""

    def __init__(
        self, *, repository: str = "wlindley/forecast",
        freshness_max_age_seconds: int = DEFAULT_CODE_QUALITY_FRESHNESS_SECONDS,
        git_history_reader: GitHistoryReader | None = None,
        test_runner: TestSuiteRunner | None = None,
    ) -> None:
        self._repository = require_non_empty_str(repository, "repository")
        self._git_history = git_history_reader or SubprocessGitHistoryReader()
        self._test_runner = test_runner or SubprocessTestSuiteRunner()
        self._descriptor = SectionDescriptor(
            section_id="code_quality", category=SectionCategory.QUALITY, title="Code Quality",
            description="Conformance ratchet, module DAG, branch coverage, test speed, and hotspots.",
            mode="in_ci", freshness_max_age_seconds=freshness_max_age_seconds,
        )

    @property
    def descriptor(self) -> SectionDescriptor:
        return self._descriptor

    def collect(self, context: CollectionContext) -> CollectionResult:
        layers_path, allowlist_path = default_contract_paths(context.repo_dir)
        contract, allowlist = load_layer_contract(layers_path), load_allowlist(allowlist_path)
        report = run_quality_analysis(context.repo_dir, layers_path=layers_path, allowlist_path=allowlist_path)
        history = self._git_history.read_history(context.repo_dir, context.generated_at - timedelta(days=_HOTSPOT_WINDOW_DAYS))
        test_run = self._test_runner.run(context.repo_dir)
        mutation = load_mutation_summary(context.history_store, context.generated_at)
        pkg_roots = tuple((pkg.name, pkg.root) for pkg in contract.packages)
        cov_by_path = {fc.path: fc.branch_coverage_pct for fc in test_run.coverage_files if fc.branch_coverage_pct is not None} if test_run.coverage_available else {}
        diff_cov = compute_diff_coverage(history.latest_merge_diff, test_run.coverage_files, coverage_available=test_run.coverage_available, coverage_reason=test_run.coverage_reason)
        cov_payload, overall_cov = _build_coverage_payload(test_run, _coverage_package_roots(context.repo_dir, contract, test_run.coverage_files), diff_cov)
        hygiene = compute_commit_hygiene(history, context.generated_at)
        hotspots = compute_hotspots(context.repo_dir, history, context.generated_at, package_roots=pkg_roots, coverage_by_path=cov_by_path, mutation_by_path={m.path: m for m in mutation.modules})
        tools = ToolVersions(QUALITY_SCHEMA_VERSION, _layers_config_hash(layers_path), f"{sys.version_info.major}.{sys.version_info.minor}", test_run.coverage_version)
        payload = {
            "repository": self._repository, "evaluatedSha": context.git.sha, "toolVersions": tools.to_dict(),
            "conformance": _build_conformance_payload(report, len(allowlist.entries)),
            "moduleDag": _build_dag_payload(report, contract), "coverage": cov_payload,
            "testSpeed": _build_test_speed_payload(test_run), "commitHygiene": hygiene.to_dict(),
            "hotspots": hotspots.to_dict(), "mutation": mutation.to_dict(),
        }
        snap = SectionSnapshot(
            self.section_id, self.category, self.title, context.generated_at,
            SectionStatus.OK if report.passed else SectionStatus.ERROR,
            _format_summary(report, len(allowlist.entries), overall_cov), payload,
            context.history_store.load_history(self.section_id), self.freshness_max_age_seconds,
        )
        point = _build_history_point(context, tools, report, len(allowlist.entries), overall_cov, diff_cov, test_run, hygiene, mutation)
        return CollectionResult(snapshot=snap, history_point=point, persist_latest=True)
