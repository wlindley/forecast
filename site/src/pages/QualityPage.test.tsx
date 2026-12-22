import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { TopoDagSvg } from "../components/quality/ModuleDagPanel";
import {
  buildDagGraph,
  buildUnifiedModules,
  computeTransitiveNeighborhood,
  isJudgeAttentionNeeded,
} from "../components/quality/qualityModels";
import { makeSampleCodeQualityPayload } from "../data/codeQualityValidator.test";
import { makeSampleCodeReviewPayload } from "../data/codeReviewValidator.test";
import { parseCodeQualityPayload, parseCodeReviewPayload } from "../data/validators";
import { buildSystemHealthSummary } from "../state/triage";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { QualityPage } from "./QualityPage";
import type { ViewPageProps } from "./pageProps";

function makeRichCodeQualityPayload(): Record<string, unknown> {
  return makeSampleCodeQualityPayload({
    moduleDag: {
      packages: [
        { name: "forecast_common", layerBand: 0, moduleCount: 4, allowedDependencies: [] },
        { name: "forecast_data", layerBand: 1, moduleCount: 10, allowedDependencies: ["forecast_common"] },
        { name: "forecasting", layerBand: 2, moduleCount: 6, allowedDependencies: ["forecast_data", "forecast_common"] },
        { name: "status_page", layerBand: 3, moduleCount: 8, allowedDependencies: ["forecasting"] },
        { name: "code_review", layerBand: 2, moduleCount: 5, allowedDependencies: ["forecast_common"] },
      ],
      nodes: [
        { module: "forecast_common.clock", path: "forecast_common/clock.py", package: "forecast_common", layerBand: 0, isPackage: false, isEntrypoint: false },
        { module: "forecast_data.storage.duckdb_store", path: "forecast_data/storage/duckdb_store.py", package: "forecast_data", layerBand: 1, isPackage: false, isEntrypoint: false },
        { module: "forecasting.base", path: "forecasting/base.py", package: "forecasting", layerBand: 2, isPackage: false, isEntrypoint: false },
      ],
      edges: [
        { source: "forecast_data.storage.duckdb_store", target: "forecast_common.clock", sourcePackage: "forecast_data", targetPackage: "forecast_common", crossPackage: true, violationKinds: [] },
        { source: "forecasting.base", target: "forecast_data.storage.duckdb_store", sourcePackage: "forecasting", targetPackage: "forecast_data", crossPackage: true, violationKinds: ["deep_import"] },
        { source: "status_page.builder", target: "forecasting.base", sourcePackage: "status_page", targetPackage: "forecasting", crossPackage: true, violationKinds: [] },
        { source: "code_review.cli", target: "forecast_common.clock", sourcePackage: "code_review", targetPackage: "forecast_common", crossPackage: true, violationKinds: [] },
      ],
    },
    hotspots: {
      windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 40,
      entries: [{
        path: "forecast_data/storage/duckdb_store.py", package: "forecast_data", sloc: 420, revisions: 8,
        weightedRevisions: 5.4, addedLines: 400, deletedLines: 120, relativeChurn: 1.88,
        hotspotRank: 0.91, branchCoveragePct: 68.0, weaklyTested: true, mutationScorePct: 62.5, survivedCount: 3,
      }],
    },
  });
}

function makeProps(overrides: Partial<ViewPageProps> = {}): ViewPageProps {
  const manifest = makeManifest({
    sections: [
      makeManifestEntry({ id: "code_review", category: "quality", title: "Code Review" }),
      makeManifestEntry({ id: "code_quality", category: "quality", title: "Code Quality" }),
    ],
  });
  const nowMs = Date.parse("2026-12-12T12:00:00Z");
  const sections = overrides.sections ?? {
    code_review: makeSectionSnapshot({
      sectionId: "code_review", category: "quality", title: "Code Review",
      payload: makeSampleCodeReviewPayload(),
    }),
    code_quality: makeSectionSnapshot({
      sectionId: "code_quality", category: "quality", title: "Code Quality",
      payload: makeRichCodeQualityPayload(),
      history: [
        { pointId: "q1", timestamp: "2026-12-10T04:00:00Z", metrics: { allowlistSize: 5, overLimitFunctionCount: 2, cycleCount: 0, layerViolationCount: 0, deepImportCount: 1, thinEntrypointCount: 0, strayFakeCount: 2, fakeMissingBoundaryCount: 0 } },
        { pointId: "q2", timestamp: "2026-12-12T04:00:00Z", metrics: { allowlistSize: 4, overLimitFunctionCount: 1, cycleCount: 0, layerViolationCount: 0, deepImportCount: 1, thinEntrypointCount: 0, strayFakeCount: 2, fakeMissingBoundaryCount: 0 } },
      ],
    }),
  };
  return {
    manifest,
    sections,
    traces: {},
    health: buildSystemHealthSummary(manifest, sections, nowMs),
    query: {},
    nowMs,
    timeZone: "UTC",
    onNavigate: () => {},
    onQueryChange: () => {},
    onLoadCompanion: () => {},
    onLoadTrace: () => {},
    ...overrides,
  };
}

describe("QualityPage & qualityModels", () => {
  it("sorts unified modules worst-BARS-first and merges hotspot/DAG metadata", () => {
    const cr = parseCodeReviewPayload(makeSampleCodeReviewPayload());
    const cq = parseCodeQualityPayload(makeRichCodeQualityPayload());
    const unified = buildUnifiedModules(cr, cq, null);
    expect(unified[0].module.path).toBe("forecast_data/storage/duckdb_store.py");
    expect(unified[0].worstLevel).toBe(3);
    expect(unified[0].weaklyTested).toBe(true);
    expect(unified[0].layerBand).toBe(1);
    expect(unified[1].module.path).toBe("code_review/rubrics.py");
    expect(unified[1].worstLevel).toBe(4);
  });

  it("renders BARS & Risks with 4 ordinal dimension cards, worst-first ledger, Unified Module Inspector, and zero row-tint", () => {
    const html = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "bars" } })} />);
    expect(html).toContain('data-view-page="quality"');
    expect(html).toContain('data-bars-dim="d1_module_depth"');
    expect(html).toContain('data-bars-dim="d4_interface_ergonomics"');
    expect(html).toContain("L1 Shallow");
    expect(html).toContain("L5 Deep");
    expect(html).toContain("Hot &amp; Weak");
    expect(html).not.toContain("row--hot-weak");
    expect(html).toContain("Quota &amp; Spend in Ops →");
    expect(html).toContain("Unified Module Inspector");
    expect(html).toContain("def query_raw(self):");
    expect(html).toContain("1-Hop DAG Neighborhood (forecast_data)");
    expect(html).toContain("↑ forecast_common");
    expect(html).toContain("↓ forecasting");
    expect(html).not.toContain('data-judge-banner="1"');
  });

  it("auto-elevates Judge Health warning banner only when judge is paused or errored", () => {
    const cappedCr = makeSampleCodeReviewPayload({
      judgeHealth: {
        activeModelId: "claude-opus-5-5-medium", rubricVersion: "1.0.0", rubricHash: "05552d03cb22",
        citationGroundingPct: 96.4, groundedCitations: 108, totalCitations: 112,
        flipRate30dPct: 6.7, auditComparisons30d: 30, cacheHitRatePct: 88.2, cacheHits: 60, cacheMisses: 8,
        claudeWeeklyUsedPct: 78.4, claudeFiveHourUsedPct: 12.0, maxClaudeQuotaPct: 75.0, quotaCapped: true,
        monthlySpendUsd: 4.18,
      },
    });
    expect(isJudgeAttentionNeeded(parseCodeReviewPayload(cappedCr), "ok")).toBe(true);
    const props = makeProps({
      sections: {
        code_review: makeSectionSnapshot({ sectionId: "code_review", category: "quality", title: "Code Review", status: "stale", payload: cappedCr }),
        code_quality: makeSectionSnapshot({ sectionId: "code_quality", category: "quality", title: "Code Quality", payload: makeRichCodeQualityPayload() }),
      },
    });
    const html = renderToStaticMarkup(<QualityPage {...props} />);
    expect(html).toContain('data-judge-banner="1"');
    expect(html).toContain("Paused (Claude quota cap reached)");
  });

  it("computes transitive DAG neighborhoods and renders phone Band 3->0 list plus laptop topological SVG", () => {
    const cq = parseCodeQualityPayload(makeRichCodeQualityPayload());
    const cr = parseCodeReviewPayload(makeSampleCodeReviewPayload());
    const graph = buildDagGraph(cq.moduleDag, cr);
    const hood = computeTransitiveNeighborhood(graph, "forecasting");
    expect(hood.upstream.has("forecast_data")).toBe(true);
    expect(hood.upstream.has("forecast_common")).toBe(true);
    expect(hood.downstream.has("status_page")).toBe(true);
    expect(hood.upstream.has("code_review")).toBe(false);

    const html = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "dag", pkg: "forecasting" } })} />);
    expect(html).toContain("Full Graph (Fullscreen)");
    expect(html).toContain('data-dag-row="forecasting"');
    expect(html).toContain('data-dag-node="forecasting"');
    expect(html).toContain('data-dag-node="code_review"');
    expect(html).toContain('opacity="0.2"');
    expect(html).toContain("Package 1-Hop Inspector");
    expect(html).toContain('data-violating-edge="true"');
  });

  it("renders DAG SVG in 4 z-order layers so cross-band active edges paint above dimmed nodes and auto-opens mobile inspector on ?pkg=", () => {
    const withPkg = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "dag", pkg: "code_review" } })} />);
    const iDimEdges = withPkg.indexOf('data-dag-layer="dimmed-edges"');
    const iDimNodes = withPkg.indexOf('data-dag-layer="dimmed-nodes"');
    const iActEdges = withPkg.indexOf('data-dag-layer="active-edges"');
    const iActNodes = withPkg.indexOf('data-dag-layer="active-nodes"');
    expect(iDimEdges).toBeGreaterThan(-1);
    expect(iDimNodes).toBeGreaterThan(iDimEdges);
    expect(iActEdges).toBeGreaterThan(iDimNodes);
    expect(iActNodes).toBeGreaterThan(iActEdges);

    const iDimmedForecastData = withPkg.indexOf('data-dag-node="forecast_data"');
    const iCrossBandEdge = withPkg.indexOf('data-dag-edge="code_review-&gt;forecast_common"');
    expect(iDimmedForecastData).toBeGreaterThan(iDimNodes);
    expect(iDimmedForecastData).toBeLessThan(iActEdges);
    expect(iCrossBandEdge).toBeGreaterThan(iActEdges);
    expect(iCrossBandEdge).toBeLessThan(iActNodes);
    expect(withPkg).toContain('data-inspector-backdrop="1"');

    const withoutPkg = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "dag" } })} />);
    expect(withoutPkg).not.toContain('data-inspector-backdrop="1"');

    const cq = parseCodeQualityPayload(makeRichCodeQualityPayload());
    const cr = parseCodeReviewPayload(makeSampleCodeReviewPayload());
    const fsSvg = renderToStaticMarkup(<TopoDagSvg graph={buildDagGraph(cq.moduleDag, cr)} focusPkg="code_review" width={720} isFullscreen onHover={() => {}} onSelect={() => {}} />);
    const vbMatch = fsSvg.match(/viewBox="0 0 (\d+) (\d+)"/);
    expect(Number(vbMatch?.[2] ?? 0)).toBeGreaterThanOrEqual(420);
    expect(fsSvg).toContain('font-size="12"');
    expect(fsSvg).toContain("min-width:");
  });

  it("renders Conformance mode with 4 KPIs, Anti-Goodhart pincers, scrubbable trend, coverage, mutation card, and nowrap CTA", () => {
    const html = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "conformance" } })} />);
    expect(html).toContain("CI Ratchet");
    expect(html).toContain("DAG Violations");
    expect(html).toContain("Anti-Goodhart Pincers");
    expect(html).toContain("checks at 0 violations");
    expect(html).toContain('data-scrub-surface="1"');
    expect(html).toContain("Branch &amp; Diff Coverage");
    expect(html).toContain("Mutation Testing");
    expect(html).toContain('<span class="nowrap-inline">Ops &amp; Spend →</span>');
    expect(html).toContain('<span class="tier3-chev" aria-hidden="true">▾</span>');

    const barsHtml = renderToStaticMarkup(<QualityPage {...makeProps({ query: { tab: "bars" } })} />);
    expect(barsHtml).toMatch(/<tr class="is-clickable[^"]*" data-module-row="forecast_data\/storage\/duckdb_store\.py"/);
    expect(barsHtml).toContain('<span class="tier3-chev" aria-hidden="true">▾</span>');
  });
});
