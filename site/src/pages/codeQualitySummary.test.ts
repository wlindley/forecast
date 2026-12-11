import { describe, expect, it } from "vitest";
import { makeSampleCodeQualityPayload } from "../data/codeQualityValidator.test";
import { parseCodeQualityPayload } from "../data/validators";
import {
  SEVERITY_META,
  classifyViolationKind,
  summarizeCodeQuality,
} from "./codeQualitySummary";

function makeCleanPayload(overrides: Record<string, unknown> = {}) {
  return parseCodeQualityPayload(makeSampleCodeQualityPayload({
    conformance: {
      passed: true, maxSlocLimit: 30, totalFunctions: 100, overLimitFunctionCount: 0,
      allowlistSize: 0, newViolationCount: 0, staleAllowlistCount: 0,
      violationCounts: { import_cycle: 0, layer_violation: 0, deep_import: 0, mock_import: 0, stray_fake: 0 },
      topOffenders: [],
      moduleDepth: { passThroughCount: 0, medianDepthRatio: 6.5, packageExports: [{ package: "quality", publicExportCount: 8, hasExplicitAll: true }] },
      testHygiene: { testFileCount: 5, testMethodCount: 25, mockUsageCount: 0, strayFakeCount: 0, fakeMissingBoundaryCount: 0, zeroAssertionTestCount: 0, privateAttrAccessCount: 0 },
      docs: { moduleCount: 10, documentedCount: 10, missingUserCount: 0, missingMaintainerCount: 0 },
    },
    moduleDag: { packages: [{ name: "quality", layerBand: 0, moduleCount: 10, allowedDependencies: [] }], nodes: [], edges: [] },
    hotspots: { windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 10, entries: [] },
    ...overrides,
  }));
}

describe("codeQualitySummary", () => {
  it("classifies violation kinds into explicit severity tiers with human labels", () => {
    expect(classifyViolationKind("import_cycle").severity).toBe("critical");
    expect(classifyViolationKind("layer_violation").severity).toBe("critical");
    expect(classifyViolationKind("mock_import").severity).toBe("critical");
    expect(classifyViolationKind("deep_import").severity).toBe("warning");
    expect(classifyViolationKind("stray_fake").severity).toBe("warning");
    expect(classifyViolationKind("function_too_long").severity).toBe("warning");
    expect(classifyViolationKind("missing_doc_section").severity).toBe("info");
    expect(classifyViolationKind("unknown_future_kind").severity).toBe("info");
    expect(SEVERITY_META.critical.label).toBe("Critical");
    expect(SEVERITY_META.warning.label).toBe("Warning");
    expect(SEVERITY_META.info.label).toBe("Info");
    expect(SEVERITY_META.ok.label).toBe("Healthy");
  });

  it("ranks non-zero findings by severity and computes per-section summaries", () => {
    const payload = parseCodeQualityPayload(makeSampleCodeQualityPayload());
    const summary = summarizeCodeQuality(payload);

    // Sample payload has 1 weaklyTested hotspot -> critical overall.
    expect(summary.overallSeverity).toBe("critical");
    expect(summary.counts.critical).toBeGreaterThanOrEqual(1);
    expect(summary.counts.warning).toBeGreaterThanOrEqual(1);

    // Findings are sorted Critical -> Warning -> Info.
    const order = { critical: 0, warning: 1, info: 2, ok: 3 } as const;
    for (let i = 1; i < summary.findings.length; i += 1) {
      expect(order[summary.findings[i].severity]).toBeGreaterThanOrEqual(
        order[summary.findings[i - 1].severity],
      );
    }
    expect(summary.findings[0].severity).toBe("critical");
    expect(summary.findings[0].label).toBe("Hot & weakly tested files");
    expect(summary.sections.hotspots.severity).toBe("critical");
    expect(summary.sections.dag.severity).toBe("warning");
    expect(summary.sections.conformance.severity).toBe("warning");
    expect(summary.sections.coverage.severity).toBe("ok");
  });

  it("reports Healthy overall with zero findings when all checks are clean", () => {
    const summary = summarizeCodeQuality(makeCleanPayload());
    expect(summary.overallSeverity).toBe("ok");
    expect(summary.findings).toEqual([]);
    expect(summary.sections.conformance.severity).toBe("ok");
    expect(summary.sections.depth.severity).toBe("ok");
    expect(summary.sections.dag.severity).toBe("ok");
    expect(summary.sections.hotspots.severity).toBe("ok");
    expect(summary.sections.coverage.severity).toBe("ok");
    expect(summary.sections.mutation.severity).toBe("info");
    expect(summary.sections.mutation.headline).toContain("awaiting");
  });

  it("surfaces failing test suites as a critical active finding with suite details", () => {
    const failing = makeCleanPayload({
      testSpeed: {
        available: true, reason: null, totalTests: 100, totalDurationSeconds: 10.0, allPassed: false,
        suites: [
          { startDir: "code_review/tests", testsRun: 10, durationSeconds: 1.0, passed: false },
          { startDir: "forecast_common/tests", testsRun: 12, durationSeconds: 1.1, passed: false },
          { startDir: "forecast_data/tests", testsRun: 20, durationSeconds: 2.0, passed: false },
          { startDir: "quality/tests", testsRun: 30, durationSeconds: 3.0, passed: false },
          { startDir: "site/tests", testsRun: 28, durationSeconds: 2.9, passed: true },
        ],
      },
    });
    const summary = summarizeCodeQuality(failing);
    expect(summary.overallSeverity).toBe("critical");
    expect(summary.counts.critical).toBe(1);
    const f = summary.findings.find((item) => item.id === "failing_tests");
    expect(f).toBeDefined();
    expect(f?.severity).toBe("critical");
    expect(f?.count).toBe(4);
    expect(f?.metric).toBe("4/5");
    expect(f?.detail).toContain("code_review/tests");
    expect(f?.detail).toContain("+1 more");

    const emptySuitesFail = makeCleanPayload({
      testSpeed: { available: true, reason: null, totalTests: 0, totalDurationSeconds: 0.1, allPassed: false, suites: [] },
    });
    const emptySummary = summarizeCodeQuality(emptySuitesFail);
    expect(emptySummary.overallSeverity).toBe("critical");
    expect(emptySummary.counts.critical).toBe(1);
    expect(emptySummary.findings[0]?.metric).toBe("failed");
  });

  it("surfaces low coverage, unavailable coverage, oversized commits, and shallow history", () => {
    const noDiff = {
      available: false, reason: "no diff", commitSha: null, commitShortSha: null, commitSubject: null,
      isMergeCommit: false, changedExecutableLines: 0, coveredChangedLines: 0, changedBranches: 0, coveredChangedBranches: 0,
      diffBranchCoveragePct: null,
    };
    const warnSummary = summarizeCodeQuality(makeCleanPayload({
      coverage: {
        available: true, reason: null, overallBranchCoveragePct: 72.4,
        totalStatements: 100, coveredStatements: 75, totalBranches: 50, coveredBranches: 35,
        packages: [], diffCoverage: noDiff,
      },
      commitHygiene: {
        windowDays: 7, availableHistoryDays: 14, isShallow: false,
        commitCount: 10, underLimitCount: 6, pctUnderLimit: 60.0, limitLoc: 200, p90Loc: 250, maxLoc: 400,
      },
    }));
    expect(warnSummary.overallSeverity).toBe("warning");
    expect(warnSummary.counts.warning).toBe(2);
    expect(warnSummary.findings.find((f) => f.id === "low_coverage")?.metric).toBe("72.4%");
    expect(warnSummary.findings.find((f) => f.id === "commit_hygiene")?.metric).toBe("60.0%");

    const infoSummary = summarizeCodeQuality(makeCleanPayload({
      coverage: {
        available: false, reason: "coverage package not installed", overallBranchCoveragePct: null,
        totalStatements: 0, coveredStatements: 0, totalBranches: 0, coveredBranches: 0,
        packages: [], diffCoverage: noDiff,
      },
      hotspots: { windowDays: 1, maxWindowDays: 90, halfLifeDays: 14, isShallow: true, totalFilesAnalyzed: 0, entries: [] },
    }));
    expect(infoSummary.overallSeverity).toBe("info");
    expect(infoSummary.counts.info).toBe(2);
    expect(infoSummary.findings.map((f) => f.id).sort()).toEqual(["coverage_unavail", "shallow_history"]);
  });

  it("surfaces conformance failures without newViolationCount and fallback depth/dag signals", () => {
    const failedGate = makeCleanPayload({
      conformance: {
        ...makeCleanPayload().conformance,
        passed: false,
      },
    });
    const gateSummary = summarizeCodeQuality(failedGate);
    expect(gateSummary.overallSeverity).toBe("critical");
    expect(gateSummary.counts.critical).toBe(1);
    expect(gateSummary.findings[0]?.id).toBe("conformance_failed");

    const dagOnly = makeCleanPayload({
      moduleDag: {
        packages: [
          { name: "a", layerBand: 0, moduleCount: 1, allowedDependencies: [] },
          { name: "b", layerBand: 1, moduleCount: 1, allowedDependencies: ["a"] },
        ],
        nodes: [],
        edges: [
          { source: "a.x", target: "b.y", sourcePackage: "a", targetPackage: "b", crossPackage: true, violationKinds: ["layer_violation"] },
        ],
      },
    });
    const dagSummary = summarizeCodeQuality(dagOnly);
    expect(dagSummary.overallSeverity).toBe("critical");
    expect(dagSummary.counts.critical).toBe(1);
    expect(dagSummary.findings[0]?.id).toBe("viol_layer_violation");
  });

  it("summarizes unavailable, stale, and low-scoring mutation snapshots in both section and active findings", () => {
    const withMut = makeCleanPayload({
      mutation: {
        available: true, status: "stale", reason: null, asOf: "2026-12-09T10:00:00Z",
        snapshotGeneratedAt: "2026-12-09T09:30:00Z", toolName: "cosmic-ray", toolVersion: "8.3.9",
        eligibleModuleCount: 20, measuredModuleCount: 10, coveragePct: 50.0, modulesEvaluatedNow: 2,
        elapsedSeconds: 45.0, timeBudgetReached: false, totalKilled: 6, totalSurvived: 4,
        totalTimeout: 0, totalMutants: 10, overallMutationScorePct: 60.0, modules: [],
      },
    });
    const summary = summarizeCodeQuality(withMut);
    expect(summary.overallSeverity).toBe("warning");
    expect(summary.counts.warning).toBe(2);
    expect(summary.sections.mutation.severity).toBe("warning");
    expect(summary.sections.mutation.headline).toContain("60.0% score");
    expect(summary.sections.mutation.headline).toContain("10/20 modules");
    expect(summary.findings.find((f) => f.id === "mutation_stale")?.metric).toBe("stale");
    expect(summary.findings.find((f) => f.id === "low_mutation")?.metric).toBe("60.0%");

    const unavailMut = makeCleanPayload({
      mutation: {
        available: false, status: "unavailable", reason: "corrupt snapshot", asOf: null,
        snapshotGeneratedAt: null, toolName: null, toolVersion: null,
        eligibleModuleCount: 0, measuredModuleCount: 0, coveragePct: null, modulesEvaluatedNow: 0,
        elapsedSeconds: null, timeBudgetReached: false, totalKilled: 0, totalSurvived: 0,
        totalTimeout: 0, totalMutants: 0, overallMutationScorePct: null, modules: [],
      },
    });
    const unavailSummary = summarizeCodeQuality(unavailMut);
    expect(unavailSummary.overallSeverity).toBe("warning");
    expect(unavailSummary.counts.warning).toBe(1);
    expect(unavailSummary.findings[0]?.id).toBe("mutation_unavail");
    expect(unavailSummary.findings[0]?.detail).toContain("corrupt snapshot");
  });
});
