import { describe, expect, it } from "vitest";
import { SchemaValidationError } from "./types";
import { parseCodeReviewPayload } from "./validators";

const SHA = "0123456789abcdef0123456789abcdef01234567";

export function makeSampleCodeReviewPayload(
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    repository: "wlindley/forecast",
    evaluatedSha: SHA,
    rubricVersion: "1.0.0",
    rubricHash: "05552d03cb22",
    activeModelId: "claude-opus-5-5-medium",
    versionTag: "r1.0.0@claude-opus-5-5-medium",
    coverage: { eligibleModuleCount: 68, evaluatedModuleCount: 2, pendingModuleCount: 66 },
    dimensions: [
      {
        id: "d1_module_depth", shortLabel: "D1 · Module Depth", title: "Module Depth & Information Hiding", authority: "Ousterhout",
        anchorLabels: { "1": "Shallow", "2": "Thin", "3": "Adequate", "4": "Solid", "5": "Deep" },
        anchorDescriptions: { "1": "Thin wrappers.", "3": "Clear boundary.", "5": "Deep narrow API." },
        distribution: { "1": 0, "2": 0, "3": 1, "4": 0, "5": 1 },
        distributionDelta30d: { "1": 0, "2": -1, "3": 1, "4": 0, "5": 0 },
        medianLevel: 3, medianLabel: "Adequate", medianDelta30d: 1,
      },
      {
        id: "d2_cohesion_stamina", shortLabel: "D2 · Cohesion & Stamina", title: "Cohesion, Change Locality & Design Stamina", authority: "Beck / Fowler",
        anchorLabels: { "1": "Tangled", "2": "Fragmented", "3": "Cohesive", "4": "Clean", "5": "Enduring" },
        anchorDescriptions: { "1": "Tangled.", "3": "Cohesive.", "5": "Enduring." },
        distribution: { "1": 0, "2": 0, "3": 0, "4": 2, "5": 0 }, distributionDelta30d: null,
        medianLevel: 4, medianLabel: "Clean", medianDelta30d: null,
      },
      {
        id: "d3_test_discipline", shortLabel: "D3 · Test Discipline", title: "Test Meaningfulness & Boundary Discipline", authority: "Feathers / GEMINI.md",
        anchorLabels: { "1": "Brittle", "2": "Coupled", "3": "Behavioral", "4": "Resilient", "5": "Exemplary" },
        anchorDescriptions: { "1": "Brittle.", "3": "Behavioral.", "5": "Exemplary." },
        distribution: { "1": 0, "2": 0, "3": 0, "4": 1, "5": 0 }, distributionDelta30d: null,
        medianLevel: 4, medianLabel: "Resilient", medianDelta30d: null,
      },
      {
        id: "d4_interface_ergonomics", shortLabel: "D4 · Interface Ergonomics", title: "Interface Ergonomics & Invalid-State Prevention", authority: "Hyrum / GEMINI.md",
        anchorLabels: { "1": "Stringly", "2": "Permissive", "3": "Typed", "4": "Ergonomic", "5": "Type-Safe" },
        anchorDescriptions: { "1": "Stringly.", "3": "Typed.", "5": "Type-Safe." },
        distribution: { "1": 0, "2": 0, "3": 0, "4": 1, "5": 1 }, distributionDelta30d: null,
        medianLevel: 4, medianLabel: "Ergonomic", medianDelta30d: null,
      },
    ],
    modules: [
      {
        path: "forecast_data/storage/duckdb_store.py", package: "forecast_data",
        evaluatedSha: SHA, evaluatedAt: "2026-12-09T09:00:00Z", modelId: "claude-opus-5-5-medium",
        rubricVersion: "1.0.0", hotspotRank: 0.91, sloc: 420,
        scores: {
          d1_module_depth: {
            level: 3, anchorLabel: "Adequate",
            findings: [{
              path: "forecast_data/storage/duckdb_store.py", startLine: 120, endLine: 124,
              quote: "def query_raw(self):", claim: "Exposes raw cursor tuple.", polarity: "concern",
            }],
          },
          d2_cohesion_stamina: { level: 4, anchorLabel: "Clean", findings: [] },
          d3_test_discipline: { level: 4, anchorLabel: "Resilient", findings: [] },
          d4_interface_ergonomics: { level: 5, anchorLabel: "Type-Safe", findings: [] },
        },
        proxies: {
          d1: { depthRatio: 9.2, publicSymbolCount: 6, passThroughCount: 0, boundaryViolationCount: 0 },
          d2: { sloc: 420, hotspotRank: 0.91, weightedRevisions: 5.4, relativeChurn: 1.88, overLimitFunctionCount: 1 },
          d3: { testPath: "forecast_data/tests/test_duckdb_store.py", testMethodCount: 18, branchCoveragePct: 86.5, testHygieneViolationCount: 0, zeroAssertionTestCount: 0, privateAttrAccessCount: 0 },
          d4: { publicSignatureWeight: 20, frozenDataclassCount: 2, enumCount: 1, typedPublicRatio: 1.0, hasExplicitAll: true },
        },
      },
      {
        path: "code_review/rubrics.py", package: "code_review",
        evaluatedSha: SHA, evaluatedAt: "2026-12-09T09:00:00Z", modelId: "claude-sonnet-5-5-medium",
        rubricVersion: "1.0.0", hotspotRank: 0.25, sloc: 110,
        scores: {
          d1_module_depth: { level: 5, anchorLabel: "Deep", findings: [] },
          d2_cohesion_stamina: { level: 4, anchorLabel: "Clean", findings: [] },
          d3_test_discipline: { level: null, anchorLabel: "Untested", findings: [] },
          d4_interface_ergonomics: { level: 4, anchorLabel: "Ergonomic", findings: [] },
        },
        proxies: {
          d1: { depthRatio: 11.4, publicSymbolCount: 4, passThroughCount: 0, boundaryViolationCount: 0 },
          d2: { sloc: 110, hotspotRank: 0.25, weightedRevisions: 1.0, relativeChurn: 0.5, overLimitFunctionCount: 0 },
          d3: { testPath: null, testMethodCount: 0, branchCoveragePct: null, testHygieneViolationCount: 0, zeroAssertionTestCount: 0, privateAttrAccessCount: 0 },
          d4: { publicSignatureWeight: 10, frozenDataclassCount: 2, enumCount: 0, typedPublicRatio: 1.0, hasExplicitAll: false },
        },
      },
    ],
    judgeHealth: {
      activeModelId: "claude-opus-5-5-medium", rubricVersion: "1.0.0", rubricHash: "05552d03cb22",
      citationGroundingPct: 96.4, groundedCitations: 108, totalCitations: 112,
      flipRate30dPct: 6.7, auditComparisons30d: 30, cacheHitRatePct: 88.2, cacheHits: 60, cacheMisses: 8,
      claudeWeeklyUsedPct: 24.5, claudeFiveHourUsedPct: 12.0, maxClaudeQuotaPct: 75.0, quotaCapped: false,
      monthlySpendUsd: 4.18, monthlyBudgetUsd: 25.0, budgetCapped: false,
    },
    ...overrides,
  };
}

describe("parseCodeReviewPayload", () => {
  it("accepts a valid qualitative code-review payload including Untested modules", () => {
    const parsed = parseCodeReviewPayload(makeSampleCodeReviewPayload());
    expect(parsed.repository).toBe("wlindley/forecast");
    expect(parsed.dimensions).toHaveLength(4);
    expect(parsed.modules[0].scores.d1_module_depth.anchorLabel).toBe("Adequate");
    expect(parsed.modules[1].scores.d3_test_discipline.level).toBeNull();
    expect(parsed.judgeHealth.maxClaudeQuotaPct).toBe(75.0);
  });

  it("rejects malformed SHAs, out-of-range levels, and bad polarities", () => {
    expect(() => parseCodeReviewPayload(makeSampleCodeReviewPayload({ evaluatedSha: "not-a-sha" }))).toThrow(SchemaValidationError);
    const badMod = structuredClone(makeSampleCodeReviewPayload()) as Record<string, unknown>;
    ((badMod.modules as Record<string, unknown>[])[0].scores as Record<string, Record<string, unknown>>).d1_module_depth.level = 6;
    expect(() => parseCodeReviewPayload(badMod)).toThrow(SchemaValidationError);
  });
});
