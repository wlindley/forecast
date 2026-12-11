/**
 * Pure severity classification and top-line summary builder for `CodeQualityPage`.
 *
 * User docs:
 *   Translates raw `CodeQualityPayload` metrics into explicit severity tiers
 *   (`critical`, `warning`, `info`, `ok`), a severity-sorted list of active
 *   findings, and concise one-line summaries for each expandable detail drawer.
 *
 * Maintainer docs:
 *   Pure data transformation depending only on `../data/types`. Keeps severity
 *   rules out of React components so they remain unit-testable and consistent
 *   across the summary header, findings list, and section headers.
 */
import type { CodeQualityPayload } from "../data/types";

export type FindingSeverity = "critical" | "warning" | "info" | "ok";

export interface SeverityMeta {
  readonly label: string;
  readonly badgeClass: string;
  readonly pillClass: string;
  readonly rank: number;
}

export const SEVERITY_META: Readonly<Record<FindingSeverity, SeverityMeta>> = {
  critical: { label: "Critical", badgeClass: "badge--error", pillClass: "pill--err", rank: 0 },
  warning: { label: "Warning", badgeClass: "badge--stale", pillClass: "pill--warn", rank: 1 },
  info: { label: "Info", badgeClass: "badge--pending", pillClass: "pill--accent", rank: 2 },
  ok: { label: "Healthy", badgeClass: "badge--ok", pillClass: "pill--ok", rank: 3 },
};

export interface ViolationKindInfo {
  readonly severity: Exclude<FindingSeverity, "ok">;
  readonly label: string;
  readonly detail: string;
}

const VIOLATION_CATALOG: Readonly<Record<string, ViolationKindInfo>> = {
  import_cycle: { severity: "critical", label: "Import cycles", detail: "Breaks the one-way module DAG" },
  layer_violation: { severity: "critical", label: "Layer violations", detail: "Imports forbidden upstream layer" },
  mock_import: { severity: "critical", label: "Mock imports", detail: "Auto-mocks banned; use boundary fakes" },
  deep_import: { severity: "warning", label: "Deep imports", detail: "Bypasses package public entrypoint" },
  thin_entrypoint: { severity: "warning", label: "Thick entrypoints", detail: "Entrypoint imports internal modules" },
  stray_fake: { severity: "warning", label: "Stray fakes", detail: "Fake defined outside package tests/fakes.py" },
  fake_missing_boundary: { severity: "warning", label: "Unbounded fakes", detail: "Fake does not implement a boundaries/ ABC" },
  function_too_long: { severity: "warning", label: "Functions over SLOC limit", detail: "Exceeds max function size guideline" },
  missing_doc_section: { severity: "info", label: "Missing module docs", detail: "Missing User or Maintainer docstring section" },
};

export function classifyViolationKind(kind: string): ViolationKindInfo {
  return VIOLATION_CATALOG[kind] ?? {
    severity: "info",
    label: kind.replace(/_/g, " "),
    detail: "Tracked conformance signal",
  };
}

export interface QualityFinding {
  readonly id: string;
  readonly severity: Exclude<FindingSeverity, "ok">;
  readonly label: string;
  readonly count: number;
  readonly metric?: string;
  readonly detail: string;
}

const MIN_BRANCH_COVERAGE_PCT = 80;
const MIN_COMMIT_HYGIENE_PCT = 80;
const MIN_MUTATION_SCORE_PCT = 70;
const MAX_LISTED_FAILING_SUITES = 3;

export interface SectionSummary {
  readonly severity: FindingSeverity;
  readonly headline: string;
}

export interface CodeQualitySummary {
  readonly overallSeverity: FindingSeverity;
  readonly counts: Readonly<{ critical: number; warning: number; info: number }>;
  readonly findings: readonly QualityFinding[];
  readonly sections: Readonly<{
    conformance: SectionSummary;
    depth: SectionSummary;
    dag: SectionSummary;
    hotspots: SectionSummary;
    coverage: SectionSummary;
    mutation: SectionSummary;
  }>;
}

function worstSeverity(severities: readonly FindingSeverity[]): FindingSeverity {
  let worst: FindingSeverity = "ok";
  for (const s of severities) {
    if (SEVERITY_META[s].rank < SEVERITY_META[worst].rank) worst = s;
  }
  return worst;
}

function effectiveViolationCounts(data: CodeQualityPayload): Map<string, number> {
  const { conformance: c, moduleDag } = data;
  const counts = new Map<string, number>();
  for (const [kind, count] of Object.entries(c.violationCounts)) {
    if (count > 0) counts.set(kind, count);
  }
  const fallbacks: readonly [string, number][] = [
    ["mock_import", c.testHygiene.mockUsageCount],
    ["function_too_long", c.overLimitFunctionCount],
    ["stray_fake", c.testHygiene.strayFakeCount],
    ["fake_missing_boundary", c.testHygiene.fakeMissingBoundaryCount],
    ["missing_doc_section", Math.max(c.docs.missingUserCount, c.docs.missingMaintainerCount)],
  ];
  for (const [kind, fallback] of fallbacks) {
    if (fallback > 0 && !counts.has(kind)) counts.set(kind, fallback);
  }
  const dagCounts = new Map<string, number>();
  for (const edge of moduleDag.edges) {
    for (const kind of edge.violationKinds) dagCounts.set(kind, (dagCounts.get(kind) ?? 0) + 1);
  }
  for (const [kind, edgeCount] of dagCounts) {
    if (!counts.has(kind)) counts.set(kind, edgeCount);
  }
  return counts;
}

function collectConformanceFindings(data: CodeQualityPayload): QualityFinding[] {
  const c = data.conformance;
  const findings: QualityFinding[] = [];
  if (c.newViolationCount > 0) {
    findings.push({ id: "new_viol", severity: "critical", label: "New conformance violations", count: c.newViolationCount, detail: "Not in ratchet allowlist — blocks CI" });
  } else if (!c.passed) {
    findings.push({ id: "conformance_failed", severity: "critical", label: "Conformance gate failing", count: 1, metric: "failed", detail: "Deterministic conformance check returned failed status" });
  }
  for (const [kind, count] of effectiveViolationCounts(data)) {
    const info = classifyViolationKind(kind);
    findings.push({ id: `viol_${kind}`, severity: info.severity, label: info.label, count, detail: info.detail });
  }
  if (c.staleAllowlistCount > 0) {
    findings.push({ id: "stale_allow", severity: "warning", label: "Stale allowlist entries", count: c.staleAllowlistCount, detail: "Resolved violations that can be removed" });
  }
  if (c.testHygiene.zeroAssertionTestCount > 0) {
    findings.push({ id: "zero_assert", severity: "info", label: "Zero-assert tests", count: c.testHygiene.zeroAssertionTestCount, detail: "Tests without explicit assertions" });
  }
  if (c.testHygiene.privateAttrAccessCount > 0) {
    findings.push({ id: "priv_attr", severity: "info", label: "Private attribute accesses in tests", count: c.testHygiene.privateAttrAccessCount, detail: "Tests reaching into _private internals" });
  }
  return findings;
}

function collectHotspotFindings(data: CodeQualityPayload): QualityFinding[] {
  const findings: QualityFinding[] = [];
  const weakHotspots = data.hotspots.entries.filter((e) => e.weaklyTested).length;
  if (weakHotspots > 0) {
    findings.push({ id: "hot_weak", severity: "critical", label: "Hot & weakly tested files", count: weakHotspots, detail: "High churn files with <80% branch coverage or <70% mutation score" });
  }
  if (data.hotspots.isShallow) {
    findings.push({ id: "shallow_history", severity: "info", label: "Shallow git history", count: 1, metric: "shallow", detail: "Hotspot churn scores are incomplete without full git history" });
  }
  return findings;
}

function formatFailingSuitesDetail(failingDirs: readonly string[]): string {
  if (failingDirs.length === 0) return "One or more test suites failed during collection";
  const listed = failingDirs.slice(0, MAX_LISTED_FAILING_SUITES).join(", ");
  const extra = failingDirs.length - MAX_LISTED_FAILING_SUITES;
  return extra > 0 ? `Failed suites: ${listed} +${extra} more` : `Failed suites: ${listed}`;
}

function collectCoverageFindings(data: CodeQualityPayload): QualityFinding[] {
  const { coverage: cov, testSpeed: spd, commitHygiene: hyg } = data;
  const findings: QualityFinding[] = [];
  if (spd.available && !spd.allPassed) {
    const failingDirs = spd.suites.filter((s) => !s.passed).map((s) => s.startDir);
    const count = failingDirs.length > 0 ? failingDirs.length : 1;
    const metric = failingDirs.length > 0 ? `${failingDirs.length}/${spd.suites.length}` : "failed";
    findings.push({ id: "failing_tests", severity: "critical", label: "Failing test suites", count, metric, detail: formatFailingSuitesDetail(failingDirs) });
  }
  if (cov.available && cov.overallBranchCoveragePct !== null && cov.overallBranchCoveragePct < MIN_BRANCH_COVERAGE_PCT) {
    findings.push({ id: "low_coverage", severity: "warning", label: "Low branch coverage", count: 1, metric: `${cov.overallBranchCoveragePct.toFixed(1)}%`, detail: `Overall branch coverage is below the ${MIN_BRANCH_COVERAGE_PCT}% target` });
  }
  if (hyg.pctUnderLimit !== null && hyg.pctUnderLimit < MIN_COMMIT_HYGIENE_PCT) {
    const oversized = Math.max(1, hyg.commitCount - hyg.underLimitCount);
    findings.push({ id: "commit_hygiene", severity: "warning", label: "Oversized commits", count: oversized, metric: `${hyg.pctUnderLimit.toFixed(1)}%`, detail: `Below ${MIN_COMMIT_HYGIENE_PCT}% target of commits <=${hyg.limitLoc} LOC (${hyg.underLimitCount}/${hyg.commitCount} in ${hyg.windowDays}d)` });
  }
  if (!cov.available) {
    findings.push({ id: "coverage_unavail", severity: "info", label: "Branch coverage unavailable", count: 1, metric: "n/a", detail: cov.reason ?? "Coverage package not installed or collection skipped" });
  }
  return findings;
}

function collectMutationFindings(data: CodeQualityPayload): QualityFinding[] {
  const mut = data.mutation;
  if (!mut) return [];
  if (!mut.available) {
    return mut.status === "unavailable"
      ? [{ id: "mutation_unavail", severity: "warning", label: "Mutation snapshot unavailable", count: 1, metric: "unavailable", detail: mut.reason ?? "Nightly mutation snapshot could not be loaded" }]
      : [];
  }
  const findings: QualityFinding[] = [];
  if (mut.status === "stale") {
    findings.push({ id: "mutation_stale", severity: "warning", label: "Stale mutation snapshot", count: 1, metric: "stale", detail: "Nightly mutation snapshot is older than the freshness threshold" });
  }
  if (mut.overallMutationScorePct !== null && mut.overallMutationScorePct < MIN_MUTATION_SCORE_PCT) {
    findings.push({ id: "low_mutation", severity: "warning", label: "Low mutation score", count: Math.max(1, mut.totalSurvived), metric: `${mut.overallMutationScorePct.toFixed(1)}%`, detail: `Overall mutation score is below the ${MIN_MUTATION_SCORE_PCT}% target (${mut.totalSurvived} surviving mutants)` });
  }
  return findings;
}

function summarizeConformanceSection(data: CodeQualityPayload): SectionSummary {
  const c = data.conformance;
  const sevList: FindingSeverity[] = [];
  if (!c.passed || c.newViolationCount > 0) sevList.push("critical");
  for (const [k, v] of Object.entries(c.violationCounts)) {
    if (v > 0) sevList.push(classifyViolationKind(k).severity);
  }
  if (c.staleAllowlistCount > 0) sevList.push("warning");
  return {
    severity: worstSeverity(sevList),
    headline: `${c.allowlistSize} allowlisted · ${c.overLimitFunctionCount} >${c.maxSlocLimit} SLOC · ${c.newViolationCount} new`,
  };
}

function summarizeDepthSection(data: CodeQualityPayload): SectionSummary {
  const { conformance: c } = data;
  const { moduleDepth: md, testHygiene: th } = c;
  const sevList: FindingSeverity[] = [];
  if (th.mockUsageCount > 0) sevList.push("critical");
  if (c.overLimitFunctionCount > 0 || th.strayFakeCount > 0 || th.fakeMissingBoundaryCount > 0) sevList.push("warning");
  if (th.zeroAssertionTestCount > 0 || th.privateAttrAccessCount > 0 || c.docs.missingUserCount > 0 || c.docs.missingMaintainerCount > 0) sevList.push("info");
  return {
    severity: worstSeverity(sevList),
    headline: `depth ${md.medianDepthRatio.toFixed(2)} · ${md.passThroughCount} pass-throughs · ${c.docs.documentedCount}/${c.docs.moduleCount} docs`,
  };
}

function summarizeDagSection(data: CodeQualityPayload): SectionSummary {
  const violating = data.moduleDag.edges.filter((e) => e.violationKinds.length > 0);
  const sevList: FindingSeverity[] = violating.flatMap((e) =>
    e.violationKinds.map((k) => classifyViolationKind(k).severity),
  );
  return {
    severity: worstSeverity(sevList),
    headline: `${data.moduleDag.packages.length} packages · ${violating.length} violating ${violating.length === 1 ? "edge" : "edges"}`,
  };
}

function summarizeHotspotsSection(data: CodeQualityPayload, hotspotFindings: readonly QualityFinding[]): SectionSummary {
  const weak = data.hotspots.entries.filter((e) => e.weaklyTested).length;
  const headline = weak > 0
    ? `${weak} hot & weakly tested of ${data.hotspots.entries.length}`
    : `${data.hotspots.entries.length} tracked · 0 weakly tested`;
  return { severity: worstSeverity(hotspotFindings.map((f) => f.severity)), headline };
}

function summarizeCoverageSection(data: CodeQualityPayload, covFindings: readonly QualityFinding[]): SectionSummary {
  const { coverage: cov, testSpeed: spd } = data;
  const covText = cov.available && cov.overallBranchCoveragePct !== null
    ? `${cov.overallBranchCoveragePct.toFixed(1)}% branch cov`
    : "coverage unavailable";
  const spdText = spd.available ? `${spd.totalTests} tests (${spd.totalDurationSeconds.toFixed(1)}s)` : "timings unavailable";
  return { severity: worstSeverity(covFindings.map((f) => f.severity)), headline: `${covText} · ${spdText}` };
}

function summarizeMutationSection(data: CodeQualityPayload, mutFindings: readonly QualityFinding[]): SectionSummary {
  const mut = data.mutation;
  if (!mut || !mut.available) {
    return mut?.status === "unavailable"
      ? { severity: worstSeverity(mutFindings.map((f) => f.severity)), headline: "snapshot unavailable" }
      : { severity: "info", headline: "awaiting first nightly run" };
  }
  const scoreTxt = mut.overallMutationScorePct !== null ? `${mut.overallMutationScorePct.toFixed(1)}% score` : "no mutants";
  return {
    severity: worstSeverity(mutFindings.map((f) => f.severity)),
    headline: `${scoreTxt} · ${mut.measuredModuleCount}/${mut.eligibleModuleCount} modules · ${mut.totalSurvived} survivors`,
  };
}

export function summarizeCodeQuality(data: CodeQualityPayload): CodeQualitySummary {
  const hotspotFindings = collectHotspotFindings(data);
  const covFindings = collectCoverageFindings(data);
  const mutFindings = collectMutationFindings(data);
  const findings = [
    ...collectConformanceFindings(data),
    ...hotspotFindings,
    ...covFindings,
    ...mutFindings,
  ].sort((a, b) => SEVERITY_META[a.severity].rank - SEVERITY_META[b.severity].rank || b.count - a.count);
  const counts = {
    critical: findings.filter((f) => f.severity === "critical").length,
    warning: findings.filter((f) => f.severity === "warning").length,
    info: findings.filter((f) => f.severity === "info").length,
  };
  const sections = {
    conformance: summarizeConformanceSection(data),
    depth: summarizeDepthSection(data),
    dag: summarizeDagSection(data),
    hotspots: summarizeHotspotsSection(data, hotspotFindings),
    coverage: summarizeCoverageSection(data, covFindings),
    mutation: summarizeMutationSection(data, mutFindings),
  };
  // Why derive overallSeverity strictly from `findings`: every non-pending section
  // escalation has a matching finding, so the top badge and Active Findings list
  // can never contradict each other.
  const overallSeverity = worstSeverity(findings.map((f) => f.severity));
  return { overallSeverity, counts, findings, sections };
}
