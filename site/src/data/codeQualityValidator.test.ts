import { describe, expect, it } from "vitest";
import { SchemaValidationError } from "./types";
import { parseCodeQualityPayload } from "./validators";

export function makeSampleCodeQualityPayload(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    repository: "wlindley/forecast",
    evaluatedSha: "0123456789abcdef0123456789abcdef01234567",
    toolVersions: {
      qualitySchemaVersion: 1, layersConfigHash: "a1b2c3d4e5f6",
      pythonVersion: "3.12", coverageVersion: "7.6.10", versionTag: "q1-py3.12-cov7.6.10-a1b2c3d4",
    },
    conformance: {
      passed: true,
      violationCounts: {
        import_cycle: 0, layer_violation: 0, deep_import: 1, thin_entrypoint: 0,
        function_too_long: 1, mock_import: 0, stray_fake: 2, fake_missing_boundary: 0, missing_doc_section: 0,
      },
      allowlistSize: 4, newViolationCount: 0, staleAllowlistCount: 0,
      maxSlocLimit: 30, totalFunctions: 120, overLimitFunctionCount: 1,
      topOffenders: [{ path: "forecast_data/store.py", symbol: "Store.query", line: 90, sloc: 36 }],
      moduleDepth: {
        passThroughCount: 2, medianDepthRatio: 6.4,
        packageExports: [{ package: "quality", publicExportCount: 14, hasExplicitAll: true }],
      },
      testHygiene: {
        testFileCount: 12, testMethodCount: 80, mockUsageCount: 0, strayFakeCount: 2,
        fakeMissingBoundaryCount: 0, zeroAssertionTestCount: 1, privateAttrAccessCount: 3,
      },
      docs: { moduleCount: 30, documentedCount: 28, missingUserCount: 2, missingMaintainerCount: 2 },
    },
    moduleDag: {
      packages: [
        { name: "forecast_data", layerBand: 0, moduleCount: 10, allowedDependencies: [] },
        { name: "forecasting", layerBand: 1, moduleCount: 6, allowedDependencies: ["forecast_data"] },
      ],
      nodes: [
        { module: "forecast_data.models", path: "forecast_data/models.py", package: "forecast_data", layerBand: 0, isPackage: false, isEntrypoint: false },
        { module: "forecasting.base", path: "forecasting/base.py", package: "forecasting", layerBand: 1, isPackage: false, isEntrypoint: false },
      ],
      edges: [
        { source: "forecasting.base", target: "forecast_data.models", sourcePackage: "forecasting", targetPackage: "forecast_data", crossPackage: true, violationKinds: ["deep_import"] },
      ],
    },
    coverage: {
      available: true, reason: null, overallBranchCoveragePct: 88.5,
      totalStatements: 1000, coveredStatements: 900, totalBranches: 200, coveredBranches: 162,
      packages: [{ package: "quality", branchCoveragePct: 95.0, coveredLines: 190, totalLines: 200, coveredBranches: 48, totalBranches: 50 }],
      diffCoverage: {
        available: true, reason: null, commitSha: "0123456789abcdef0123456789abcdef01234567",
        commitShortSha: "0123456", commitSubject: "Merge #56", isMergeCommit: true,
        changedExecutableLines: 50, coveredChangedLines: 48, changedBranches: 10, coveredChangedBranches: 9,
        diffBranchCoveragePct: 95.0,
      },
    },
    testSpeed: {
      available: true, reason: null, totalTests: 140, totalDurationSeconds: 12.5, allPassed: true,
      suites: [{ startDir: "quality/tests", testsRun: 22, durationSeconds: 2.1, passed: true }],
    },
    commitHygiene: {
      windowDays: 7, availableHistoryDays: 30, isShallow: false,
      commitCount: 10, underLimitCount: 9, pctUnderLimit: 90.0, limitLoc: 200, p90Loc: 185, maxLoc: 215,
    },
    hotspots: {
      windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 40,
      entries: [{
        path: "forecast_data/store.py", package: "forecast_data", sloc: 320, revisions: 8,
        weightedRevisions: 4.5, addedLines: 400, deletedLines: 120, relativeChurn: 1.625,
        hotspotRank: 0.85, branchCoveragePct: 68.0, weaklyTested: true,
      }],
    },
    ...overrides,
  };
}

describe("parseCodeQualityPayload", () => {
  it("accepts a valid code_quality payload with and without optional mutation fields", () => {
    const legacy = parseCodeQualityPayload(makeSampleCodeQualityPayload());
    expect(legacy.toolVersions.versionTag).toBe("q1-py3.12-cov7.6.10-a1b2c3d4");
    expect(legacy.hotspots.entries[0]?.weaklyTested).toBe(true);
    expect(legacy.hotspots.entries[0]?.mutationScorePct).toBeNull();
    expect(legacy.mutation).toBeUndefined();
    expect(legacy.moduleDag.edges[0]?.violationKinds).toEqual(["deep_import"]);

    const withMut = parseCodeQualityPayload(makeSampleCodeQualityPayload({
      hotspots: {
        windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 40,
        entries: [{
          path: "forecast_data/store.py", package: "forecast_data", sloc: 320, revisions: 8,
          weightedRevisions: 4.5, addedLines: 400, deletedLines: 120, relativeChurn: 1.625,
          hotspotRank: 0.85, branchCoveragePct: 88.0, weaklyTested: true,
          mutationScorePct: 62.5, survivedCount: 3, mutationEvaluatedAt: "2026-12-07T10:00:00Z",
        }],
      },
      mutation: {
        available: true, status: "ok", reason: null, asOf: "2026-12-09T10:00:00Z",
        snapshotGeneratedAt: "2026-12-09T09:30:00Z", toolName: "cosmic-ray", toolVersion: "8.3.9",
        eligibleModuleCount: 40, measuredModuleCount: 10, coveragePct: 25.0, modulesEvaluatedNow: 4,
        elapsedSeconds: 180.5, timeBudgetReached: false, totalKilled: 70, totalSurvived: 10,
        totalTimeout: 2, totalMutants: 82, overallMutationScorePct: 87.8,
        modules: [{
          path: "forecast_data/store.py", package: "forecast_data",
          evaluatedSha: "0123456789abcdef0123456789abcdef01234567", evaluatedAt: "2026-12-07T10:00:00Z",
          killed: 5, survived: 3, timeout: 0, total: 8, mutationScorePct: 62.5,
          survivors: [{ line: 90, operator: "core/ReplaceGtWithGtE", summary: "- a > b | + a >= b" }],
        }],
      },
    }));
    expect(withMut.hotspots.entries[0]?.mutationScorePct).toBe(62.5);
    expect(withMut.mutation?.overallMutationScorePct).toBe(87.8);
    expect(withMut.mutation?.modules[0]?.survivors[0]?.line).toBe(90);
  });

  it("rejects malformed SHA, negative counts, bad mutation payloads, and missing sub-sections", () => {
    expect(() => parseCodeQualityPayload(null)).toThrow(SchemaValidationError);
    expect(() => parseCodeQualityPayload(makeSampleCodeQualityPayload({ evaluatedSha: "not-a-sha" }))).toThrow(SchemaValidationError);
    expect(() => parseCodeQualityPayload(makeSampleCodeQualityPayload({ conformance: {} }))).toThrow(SchemaValidationError);
    expect(() => parseCodeQualityPayload(makeSampleCodeQualityPayload({ hotspots: "bad" }))).toThrow(SchemaValidationError);
    expect(() => parseCodeQualityPayload(makeSampleCodeQualityPayload({ mutation: { available: false, status: "bogus" } }))).toThrow(SchemaValidationError);
  });
});
