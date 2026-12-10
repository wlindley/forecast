import { describe, expect, it } from "vitest";
import { makeSampleCodeQualityPayload } from "../data/codeQualityValidator.test";
import { parseCodeQualityPayload } from "../data/validators";
import {
  SEVERITY_META,
  classifyViolationKind,
  summarizeCodeQuality,
} from "./codeQualitySummary";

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
    const clean = parseCodeQualityPayload(makeSampleCodeQualityPayload({
      conformance: {
        schemaVersion: 1,
        passed: true,
        maxSlocLimit: 30,
        totalFunctions: 100,
        overLimitFunctionCount: 0,
        allowlistSize: 0,
        newViolationCount: 0,
        staleAllowlistCount: 0,
        violationCounts: {
          import_cycle: 0,
          layer_violation: 0,
          deep_import: 0,
          mock_usage: 0,
          stray_fake: 0,
        },
        topOffenders: [],
        moduleDepth: {
          passThroughCount: 0,
          medianDepthRatio: 6.5,
          packageExports: [{ package: "quality", publicExportCount: 8, hasExplicitAll: true }],
        },
        testHygiene: {
          testFileCount: 5,
          testMethodCount: 25,
          mockUsageCount: 0,
          strayFakeCount: 0,
          fakeMissingBoundaryCount: 0,
          zeroAssertionTestCount: 0,
          privateAttrAccessCount: 0,
        },
        docs: { moduleCount: 10, documentedCount: 10, missingUserCount: 0, missingMaintainerCount: 0 },
      },
      moduleDag: {
        packages: [{ name: "quality", layerBand: 0, moduleCount: 10, allowedDependencies: [] }],
        nodes: [],
        edges: [],
      },
      hotspots: {
        windowDays: 30,
        maxWindowDays: 90,
        halfLifeDays: 14,
        isShallow: false,
        totalFilesAnalyzed: 10,
        entries: [],
      },
    }));
    const summary = summarizeCodeQuality(clean);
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

  it("summarizes populated and low-scoring mutation snapshots cleanly", () => {
    const withMut = parseCodeQualityPayload(makeSampleCodeQualityPayload({
      mutation: {
        available: true, status: "ok", reason: null, asOf: "2026-12-09T10:00:00Z",
        snapshotGeneratedAt: "2026-12-09T09:30:00Z", toolName: "cosmic-ray", toolVersion: "8.3.9",
        eligibleModuleCount: 20, measuredModuleCount: 10, coveragePct: 50.0, modulesEvaluatedNow: 2,
        elapsedSeconds: 45.0, timeBudgetReached: false, totalKilled: 6, totalSurvived: 4,
        totalTimeout: 0, totalMutants: 10, overallMutationScorePct: 60.0, modules: [],
      },
    }));
    const summary = summarizeCodeQuality(withMut);
    expect(summary.sections.mutation.severity).toBe("warning");
    expect(summary.sections.mutation.headline).toContain("60.0% score");
    expect(summary.sections.mutation.headline).toContain("10/20 modules");
  });
});
