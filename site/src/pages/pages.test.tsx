import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleActiveModelPayload } from "../data/activeModelValidator.test";
import { makeSampleCodeQualityPayload } from "../data/codeQualityValidator.test";
import { makeSampleCodeReviewPayload } from "../data/codeReviewValidator.test";
import { makeSampleOpsHarnessPayload } from "../data/opsHarnessValidator.test";
import { makeSamplePipelineHealthPayload } from "../data/pipelineHealthValidator.test";
import type { SectionSnapshot } from "../data/types";
import {
  makeManifest,
  makeManifestEntry,
  makeOverviewPayload,
  makeSampleModelsPayload,
  makeSampleMonteCarloModelsPayload,
  makeSectionSnapshot,
} from "../testing/fixtures";
import { ActiveModelPage } from "./ActiveModelPage";
import { CodeQualityPage } from "./CodeQualityPage";
import { CodeReviewPage } from "./CodeReviewPage";
import { DataGranularityPage } from "./DataGranularityPage";
import { ModelsPage } from "./ModelsPage";
import { OpsHarnessPage } from "./OpsHarnessPage";
import { DuplicatePageError, PageRegistry, createDefaultPageRegistry } from "./registry";
import { OverviewPage } from "./OverviewPage";
import { PipelineHealthPage } from "./PipelineHealthPage";
import { SectionPlaceholderPage } from "./SectionPlaceholderPage";

const OVERVIEW_ENTRY = makeManifestEntry();
const MODELS_ENTRY = makeManifestEntry({
  id: "models",
  category: "forecasting",
  title: "Model Performance",
  status: "pending",
  summary: "Awaiting first Model Performance snapshot.",
});
const MANIFEST = makeManifest({ appVersion: "0123456", sections: [OVERVIEW_ENTRY, MODELS_ENTRY] });
const OVERVIEW_SNAPSHOT = makeSectionSnapshot({
  payload: makeOverviewPayload(
    [
      {
        id: "overview", category: "overview", title: "System Overview",
        description: "Build metadata.", mode: "in_ci", freshnessMaxAgeSeconds: 129600,
      },
      {
        id: "models", category: "forecasting", title: "Model Performance",
        description: "Top-N leaderboard.", mode: "external", freshnessMaxAgeSeconds: 129600,
      },
    ],
    { appVersion: "0123456" },
  ) as unknown as Readonly<Record<string, unknown>>,
  history: [
    {
      pointId: "2026-12-08T04:00:00Z-0123456-push",
      timestamp: "2026-12-08T04:00:00Z",
      metrics: { gitShortSha: "0123456", trigger: "push", appVersion: "0123456" },
    },
  ],
});

describe("PageRegistry and pages", () => {
  it("resolves overview and code_quality pages, unknown IDs to placeholder, and rejects duplicates", () => {
    const registry = createDefaultPageRegistry();
    expect(registry.resolve("overview")).toBe(OverviewPage);
    expect(registry.resolve("active_model")).toBe(ActiveModelPage);
    expect(registry.resolve("models")).toBe(ModelsPage);
    expect(registry.resolve("code_quality")).toBe(CodeQualityPage);
    expect(registry.resolve("code_review")).toBe(CodeReviewPage);
    expect(registry.resolve("pipeline_health")).toBe(PipelineHealthPage);
    expect(registry.resolve("ops_harness")).toBe(OpsHarnessPage);
    expect(registry.resolve("data_granularity")).toBe(DataGranularityPage);
    expect(registry.resolve("unknown_section")).toBe(SectionPlaceholderPage);
    const registeredIds = registry.registeredIds();
    expect(registeredIds[0]).toBe("overview");
    expect(new Set(registeredIds).size).toBe(registeredIds.length);
    expect(registeredIds).toEqual(
      expect.arrayContaining([
        "overview",
        "active_model",
        "models",
        "pipeline_health",
        "code_quality",
        "code_review",
        "ops_harness",
        "data_granularity",
      ]),
    );

    const custom = new PageRegistry([{ sectionId: "overview", Component: OverviewPage }]);
    expect(() => custom.register({ sectionId: "overview", Component: OverviewPage })).toThrow(DuplicatePageError);
  });

  it("renders OverviewPage with build metadata, section health table, and build history in local time", () => {
    const html = renderToStaticMarkup(
      <OverviewPage
        manifest={MANIFEST}
        entry={OVERVIEW_ENTRY}
        snapshot={OVERVIEW_SNAPSHOT}
        onNavigate={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(html).toContain("wlindley/forecast");
    expect(html).toContain("0123456");
    expect(html).toContain("2026-12-07 22:59 EST");
    expect(html).toContain('title="2026-12-08T03:59:00Z"');
    expect(html).toContain("2026-12-07 23:00 EST");
    expect(html).toContain('title="2026-12-08T04:00:00Z"');
    expect(html).not.toContain("(UTC)");
    expect(html).toContain("Model Performance");
    expect(html).toContain("Pending");
    expect(html).toContain("Recent Build History");

    const pacificHtml = renderToStaticMarkup(
      <OverviewPage
        manifest={MANIFEST}
        entry={OVERVIEW_ENTRY}
        snapshot={OVERVIEW_SNAPSHOT}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(pacificHtml).toContain("2026-12-07 20:00 PST");
  });

  it("renders SectionPlaceholderPage for pending and live external snapshots in local time", () => {
    const pendingHtml = renderToStaticMarkup(
      <SectionPlaceholderPage
        manifest={MANIFEST}
        entry={MODELS_ENTRY}
        snapshot={null}
        onNavigate={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(pendingHtml).toContain("Model Performance");
    expect(pendingHtml).toContain("Awaiting first Model Performance snapshot.");
    expect(pendingHtml).toContain("2026-12-07 23:00 EST");
    expect(pendingHtml).toContain('title="2026-12-08T04:00:00Z"');

    const liveSnap: SectionSnapshot = {
      ...OVERVIEW_SNAPSHOT,
      sectionId: "models",
      category: "forecasting",
      title: "Model Performance",
      payload: { activeCount: 5 },
      history: [],
    };
    const liveHtml = renderToStaticMarkup(
      <SectionPlaceholderPage
        manifest={MANIFEST}
        entry={{ ...MODELS_ENTRY, status: "ok" }}
        snapshot={liveSnap}
        onNavigate={() => {}}
      />,
    );
    expect(liveHtml).toContain("activeCount");
  });

  it("renders CodeQualityPage with all 5 views, version markers, violating edges, blob links, and graceful fallbacks", () => {
    const cqEntry = makeManifestEntry({
      id: "code_quality",
      category: "quality",
      title: "Code Quality",
      updatedAt: "2026-12-09T04:00:00Z",
      summary: "Conformance pass · 4 allowlisted · 1 >30 SLOC · 88.5% branch cov",
    });
    const cqSnap = makeSectionSnapshot({
      sectionId: "code_quality",
      category: "quality",
      title: "Code Quality",
      generatedAt: "2026-12-09T04:00:00Z",
      summary: cqEntry.summary,
      payload: makeSampleCodeQualityPayload(),
      history: [
        {
          pointId: "p1", timestamp: "2026-12-08T04:00:00Z",
          metrics: {
            toolVersionTag: "q1-py3.12-covnone-a1b2c3d4", allowlistSize: 6, overLimitFunctionCount: 2,
            cycleCount: 0, layerViolationCount: 0, deepImportCount: 1, thinEntrypointCount: 0, strayFakeCount: 2, fakeMissingBoundaryCount: 0,
          },
        },
        {
          pointId: "p2", timestamp: "2026-12-09T04:00:00Z",
          metrics: {
            toolVersionTag: "q1-py3.12-cov7.6.10-a1b2c3d4", allowlistSize: 4, overLimitFunctionCount: 1,
            cycleCount: 0, layerViolationCount: 0, deepImportCount: 1, thinEntrypointCount: 0, strayFakeCount: 2, fakeMissingBoundaryCount: 0,
          },
        },
      ],
    });
    const html = renderToStaticMarkup(
      <CodeQualityPage
        manifest={MANIFEST}
        entry={cqEntry}
        snapshot={cqSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(html).toContain("Code Quality Summary");
    expect(html).toContain("2026-12-07");
    expect(html).toContain("2026-12-08");
    expect(html).not.toContain(">2026-12-09<");
    expect(html).toContain("Critical");
    expect(html).toContain("Warning");
    expect(html).toContain('data-section="hotspots"');
    expect(html).toContain('data-section="conformance"');
    expect(html).toContain('data-section="depth"');
    expect(html).toContain('data-section="dag"');
    expect(html).toContain('data-section="coverage"');
    expect(html).toContain("Conformance &amp; Allowlist Trends");
    expect(html).toContain("Function Size vs. Module Depth");
    expect(html).toContain("Module DAG &amp; Layer Boundaries");
    expect(html).toContain("Top-15 Behavioral Hotspots");
    expect(html).toContain("Branch &amp; Diff Coverage");
    expect(html).toContain("Feedback-Loop Speed &amp; Commit Hygiene");
    expect(html).toContain('data-version-marker="q1-py3.12-cov7.6.10-a1b2c3d4"');
    expect(html).toContain('data-violating-edge="true"');
    expect(html).toContain("https://github.com/wlindley/forecast/blob/0123456789abcdef0123456789abcdef01234567/forecast_data/store.py#L90");
    expect(html).toContain("row--hot-weak");
    expect(html).toContain("Hot &amp; weakly tested");

    const degradedSnap: SectionSnapshot = {
      ...cqSnap,
      payload: makeSampleCodeQualityPayload({
        coverage: { available: false, reason: "coverage not installed", overallBranchCoveragePct: null, totalStatements: 0, coveredStatements: 0, totalBranches: 0, coveredBranches: 0, packages: [], diffCoverage: { available: false, reason: "coverage not installed", commitSha: null, commitShortSha: null, commitSubject: null, isMergeCommit: false, changedExecutableLines: 0, coveredChangedLines: 0, changedBranches: 0, coveredChangedBranches: 0, diffBranchCoveragePct: null } },
        hotspots: { windowDays: 1, maxWindowDays: 90, halfLifeDays: 14, isShallow: true, totalFilesAnalyzed: 0, entries: [] },
      }),
    };
    const degradedHtml = renderToStaticMarkup(
      <CodeQualityPage manifest={MANIFEST} entry={cqEntry} snapshot={degradedSnap} onNavigate={() => {}} />,
    );
    expect(degradedHtml).toContain("Unavailable — coverage not installed");
    expect(degradedHtml).toContain("Shallow git checkout");
    expect(degradedHtml).toContain("Branch coverage unavailable");

    const failingTestsSnap: SectionSnapshot = {
      ...cqSnap,
      payload: makeSampleCodeQualityPayload({
        hotspots: { windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 40, entries: [] },
        testSpeed: {
          available: true, reason: null, totalTests: 50, totalDurationSeconds: 4.2, allPassed: false,
          suites: [
            { startDir: "quality/tests", testsRun: 25, durationSeconds: 2.1, passed: false },
            { startDir: "site/tests", testsRun: 25, durationSeconds: 2.1, passed: true },
          ],
        },
      }),
    };
    const failingTestsHtml = renderToStaticMarkup(
      <CodeQualityPage manifest={MANIFEST} entry={cqEntry} snapshot={failingTestsSnap} onNavigate={() => {}} />,
    );
    expect(failingTestsHtml).toContain("Failing test suites");
    expect(failingTestsHtml).toContain("1/2");
    expect(failingTestsHtml).toContain("quality/tests");
    expect(failingTestsHtml).toContain("1 critical");

    const commonSnap: SectionSnapshot = {
      ...cqSnap,
      payload: makeSampleCodeQualityPayload({
        moduleDag: {
          packages: [
            { name: "forecast_common", layerBand: 0, moduleCount: 5, allowedDependencies: [] },
            { name: "forecast_data", layerBand: 1, moduleCount: 10, allowedDependencies: ["forecast_common"] },
            { name: "status_page", layerBand: 1, moduleCount: 12, allowedDependencies: ["forecast_common"] },
            { name: "forecasting", layerBand: 2, moduleCount: 6, allowedDependencies: ["forecast_common", "forecast_data"] },
          ],
          nodes: [
            { module: "forecast_common.clock", path: "forecast_common/clock.py", package: "forecast_common", layerBand: 0, isPackage: false, isEntrypoint: false },
            { module: "forecasting.models", path: "forecasting/models.py", package: "forecasting", layerBand: 2, isPackage: false, isEntrypoint: false },
          ],
          edges: [
            { source: "forecasting.models", target: "forecast_common.clock", sourcePackage: "forecasting", targetPackage: "forecast_common", crossPackage: true, violationKinds: [] },
            { source: "forecast_common.clock", target: "status_page.builder", sourcePackage: "forecast_common", targetPackage: "status_page", crossPackage: true, violationKinds: ["layer_violation"] },
          ],
        },
        coverage: {
          available: true, reason: null, overallBranchCoveragePct: 92.0,
          totalStatements: 500, coveredStatements: 460, totalBranches: 100, coveredBranches: 92,
          packages: [
            { package: "forecast_common", branchCoveragePct: 98.5, coveredLines: 197, totalLines: 200, coveredBranches: 39, totalBranches: 40 },
          ],
          diffCoverage: { available: false, reason: "no parent", commitSha: null, commitShortSha: null, commitSubject: null, isMergeCommit: false, changedExecutableLines: 0, coveredChangedLines: 0, changedBranches: 0, coveredChangedBranches: 0, diffBranchCoveragePct: null },
        },
      }),
    };
    const commonHtml = renderToStaticMarkup(
      <CodeQualityPage manifest={MANIFEST} entry={cqEntry} snapshot={commonSnap} onNavigate={() => {}} />,
    );
    expect(commonHtml).toContain("forecast_common");
    expect(commonHtml).toContain("B2");
    expect(commonHtml).toContain("98.5%");
    expect(commonHtml).toContain("forecasting -&gt; forecast_common (1 edge)");
  });

  it("renders CodeReviewPage pending state and live 4-view advisory dashboard", () => {
    const crEntry = makeManifestEntry({
      id: "code_review",
      category: "quality",
      title: "Qualitative Code Review",
      updatedAt: "2026-12-09T09:00:00Z",
      summary: "2/68 modules reviewed · rubric v1.0.0 · 96% grounded",
    });
    const pendingHtml = renderToStaticMarkup(
      <CodeReviewPage
        manifest={MANIFEST}
        entry={{ ...crEntry, status: "pending", summary: "Awaiting first Qualitative Code Review snapshot." }}
        snapshot={null}
        onNavigate={() => {}}
      />,
    );
    expect(pendingHtml).toContain("Awaiting first Qualitative Code Review snapshot.");

    const crSnap = makeSectionSnapshot({
      sectionId: "code_review",
      category: "quality",
      title: "Qualitative Code Review",
      generatedAt: "2026-12-09T09:00:00Z",
      freshnessMaxAgeSeconds: 172800,
      summary: crEntry.summary,
      payload: makeSampleCodeReviewPayload(),
      history: [
        { pointId: "r1", timestamp: "2026-11-09T09:00:00Z", metrics: { versionTag: "r1.0.0@claude-sonnet-5-5-medium", d1Median: 3, d2Median: 4, d3Median: 4, d4Median: 4 } },
        { pointId: "r2", timestamp: "2026-12-09T09:00:00Z", metrics: { versionTag: "r1.0.0@claude-opus-5-5-medium", d1Median: 4, d2Median: 4, d3Median: 4, d4Median: 4 } },
      ],
    });
    const html = renderToStaticMarkup(
      <CodeReviewPage
        manifest={MANIFEST}
        entry={crEntry}
        snapshot={crSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(html).toContain("Dimension Distributions &amp; Ordinal Median Trends");
    expect(html).toContain("2026-11-09");
    expect(html).toContain("2026-12-09");
    expect(html).toContain("No Composite Score");
    expect(html).toContain('data-version-marker="r1.0.0@claude-opus-5-5-medium"');
    expect(html).toContain("Module × Dimension Heatmap");
    expect(html).toContain("Adequate");
    expect(html).toContain("Deep");
    expect(html).toContain("Untested");
    expect(html).toContain("Depth ratio: 9.20");
    expect(html).toContain("https://github.com/wlindley/forecast/blob/0123456789abcdef0123456789abcdef01234567/forecast_data/storage/duckdb_store.py#L120-L124");
    expect(html).toContain("Judge Health &amp; Anti-Drift Telemetry");
    expect(html).toContain("96.4%");
    expect(html).toContain("6.7%");
    expect(html).toContain("W:24.5% / 5h:12%");
    expect(html).toContain("$4.18 est. MTD");
    expect(html).not.toContain("Qualitative Code Review Error");
    expect(html).not.toContain("Qualitative Code Review Warning");

    const staleHtml = renderToStaticMarkup(
      <CodeReviewPage
        manifest={MANIFEST}
        entry={{ ...crEntry, status: "stale", summary: "2/68 modules reviewed · stale (80.0h since last review)" }}
        snapshot={crSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(staleHtml).toContain("Qualitative Code Review Warning");
    expect(staleHtml).toContain("stale (80.0h since last review)");

    const basePayload = makeSampleCodeReviewPayload();
    const errPayload = {
      ...basePayload,
      coverage: { eligibleModuleCount: 68, evaluatedModuleCount: 0, pendingModuleCount: 68 },
      modules: [],
      judgeHealth: { ...(basePayload.judgeHealth as Record<string, unknown>), quotaUnavailable: true, quotaCapped: true },
    };
    const errHtml = renderToStaticMarkup(
      <CodeReviewPage
        manifest={MANIFEST}
        entry={{ ...crEntry, status: "error", summary: "0/68 modules reviewed · quota telemetry unavailable" }}
        snapshot={{ ...crSnap, status: "error", payload: errPayload }}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(errHtml).toContain("Qualitative Code Review Error");
    expect(errHtml).toContain("Quota telemetry unavailable");
  });

  it("renders CodeQualityPage mutation score column, age badges, and MutationTestingCard", () => {
    const cqEntry = makeManifestEntry({
      id: "code_quality", category: "quality", title: "Code Quality",
      updatedAt: "2026-12-09T10:00:00Z", summary: "ok",
    });
    const pendingSnap = makeSectionSnapshot({
      sectionId: "code_quality", category: "quality", title: "Code Quality",
      generatedAt: "2026-12-09T10:00:00Z", payload: makeSampleCodeQualityPayload(), history: [],
    });
    const pendingHtml = renderToStaticMarkup(
      <CodeQualityPage manifest={MANIFEST} entry={cqEntry} snapshot={pendingSnap} onNavigate={() => {}} />,
    );
    expect(pendingHtml).toContain("Mutation Score");
    expect(pendingHtml).toContain("Mutation Testing");
    expect(pendingHtml).toContain("Awaiting first nightly mutation testing run.");

    const popSnap = makeSectionSnapshot({
      sectionId: "code_quality", category: "quality", title: "Code Quality",
      generatedAt: "2026-12-09T10:00:00Z",
      payload: makeSampleCodeQualityPayload({
        hotspots: {
          windowDays: 30, maxWindowDays: 90, halfLifeDays: 14, isShallow: false, totalFilesAnalyzed: 40,
          entries: [{
            path: "forecast_data/store.py", package: "forecast_data", sloc: 320, revisions: 8,
            weightedRevisions: 4.5, addedLines: 400, deletedLines: 120, relativeChurn: 1.625,
            hotspotRank: 0.85, branchCoveragePct: 92.0, weaklyTested: true,
            mutationScorePct: 62.5, survivedCount: 3, mutationEvaluatedAt: "2026-12-07T10:00:00Z",
          }],
        },
        mutation: {
          available: true, status: "ok", reason: null, asOf: "2026-12-09T10:00:00Z",
          snapshotGeneratedAt: "2026-12-09T09:30:00Z", toolName: "cosmic-ray", toolVersion: "8.3.9",
          eligibleModuleCount: 40, measuredModuleCount: 10, coveragePct: 25.0, modulesEvaluatedNow: 4,
          elapsedSeconds: 180.5, timeBudgetReached: true, totalKilled: 70, totalSurvived: 10,
          totalTimeout: 2, totalMutants: 82, overallMutationScorePct: 87.8,
          modules: [{
            path: "forecast_data/store.py", package: "forecast_data",
            evaluatedSha: "0123456789abcdef0123456789abcdef01234567", evaluatedAt: "2026-12-07T10:00:00Z",
            killed: 5, survived: 3, timeout: 0, total: 8, mutationScorePct: 62.5,
            survivors: [{ line: 90, operator: "core/ReplaceGtWithGtE", summary: "- a > b | + a >= b" }],
          }],
        },
      }),
      history: [],
    });
    const popHtml = renderToStaticMarkup(
      <CodeQualityPage
        manifest={MANIFEST}
        entry={cqEntry}
        snapshot={popSnap}
        onNavigate={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(popHtml).toContain("cosmic-ray 8.3.9");
    expect(popHtml).toContain("87.8%");
    expect(popHtml).toContain("62.5%");
    expect(popHtml).toContain("2d ago");
    expect(popHtml).toContain('title="2026-12-07 05:00 EST"');
    expect(popHtml).toContain("Budget reached");
    expect(popHtml).toContain("core/ReplaceGtWithGtE");
    expect(popHtml).toContain("https://github.com/wlindley/forecast/blob/0123456789abcdef0123456789abcdef01234567/forecast_data/store.py#L90");
  });

  it("renders ActiveModelPage pending fallback and full active forecaster dashboard", () => {
    const amEntry = makeManifestEntry({
      id: "active_model", category: "forecasting", title: "Active Forecaster",
      status: "pending", summary: "Awaiting initial active forecaster snapshot.",
    });
    const pendingHtml = renderToStaticMarkup(
      <ActiveModelPage manifest={MANIFEST} entry={amEntry} snapshot={null} onNavigate={() => {}} />,
    );
    expect(pendingHtml).toContain("Active Forecaster");
    expect(pendingHtml).toContain("Awaiting initial active forecaster snapshot.");

    const awaitingSnap = makeSectionSnapshot({
      sectionId: "active_model", category: "forecasting", title: "Active Forecaster",
      status: "pending", payload: { awaitingFirstSnapshot: true }, history: [],
    });
    const awaitingHtml = renderToStaticMarkup(
      <ActiveModelPage manifest={MANIFEST} entry={amEntry} snapshot={awaitingSnap} onNavigate={() => {}} />,
    );
    expect(awaitingHtml).toContain("Awaiting initial active forecaster snapshot.");

    const liveSnap = makeSectionSnapshot({
      sectionId: "active_model", category: "forecasting", title: "Active Forecaster",
      status: "ok", payload: makeSampleActiveModelPayload(), history: [],
    });
    const liveHtml = renderToStaticMarkup(
      <ActiveModelPage
        manifest={MANIFEST}
        entry={{ ...amEntry, status: "ok" }}
        snapshot={liveSnap}
        onNavigate={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(liveHtml).toContain("quantile-v2@2");
    expect(liveHtml).toContain("Timezone: America/New_York");
    expect(liveHtml).toContain("Axis in local time (America/New_York)");
    expect(liveHtml).toContain("EST");
    expect(liveHtml).not.toContain("(PT)");
    expect(liveHtml).toContain("Switches: Sat/Sun (Pacific)");
    expect(liveHtml).toContain("Pinball τ=0.999 · 999:1 shortfall:excess");
    expect(liveHtml).toContain("Heatpump Fleet Total");
    expect(liveHtml).toContain("NZ National Grid Total");
    expect(liveHtml).toContain("Trailing 30 Days");
    expect(liveHtml).toContain("Trailing 24 Hours");
    expect(liveHtml).toContain("Trailing 1 Hour");
    expect(liveHtml.indexOf("Trailing 30 Days")).toBeLessThan(liveHtml.indexOf("Trailing 24 Hours"));
    expect(liveHtml.indexOf("Trailing 24 Hours")).toBeLessThan(liveHtml.indexOf("Trailing 1 Hour"));
    expect(liveHtml).toContain("99.92%");
    expect(liveHtml).toContain("0.420 kW");
    expect(liveHtml).toContain("Active Forecaster Timeline");
    expect(liveHtml).toContain("Weekend promotion");
    expect(liveHtml).toContain("Worst 30d Exceedances");
    expect(liveHtml).toContain("12.4 kW");
    expect(liveHtml).toContain('data-switch-marker="quantile-v2@2"');
    expect(liveHtml).toContain('data-blended-rollup="1"');
    expect(liveHtml).toContain("All Series Blend");
    expect(liveHtml).toContain("Series on Graph");

    const multiHorizonSnap = makeSectionSnapshot({
      sectionId: "active_model", category: "forecasting", title: "Active Forecaster",
      status: "ok",
      payload: makeSampleActiveModelPayload({
        horizonSlug: "1h",
        horizons: [
          { slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "active_model_1h", dataPath: "data/sections/active_model_1h.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z", summary: "ok", activeForecasterId: "quantile-v2@2", coverage30dPct: 99.69, normalizedPinball30dPct: 0.05, exceedances30d: 24 },
          { slug: "1w", horizonSeconds: 604800, label: "1 Week", sectionId: "active_model_1w", dataPath: "data/sections/active_model_1w.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z", summary: "ok", activeForecasterId: "dshw@1", coverage30dPct: 99.4, normalizedPinball30dPct: 0.12, exceedances30d: 30 },
          { slug: "1m", horizonSeconds: 2592000, label: "1 Month", sectionId: "active_model_1m", dataPath: "data/sections/active_model_1m.json", status: "pending", generatedAt: "2026-11-14T16:00:00Z", summary: "pending", activeForecasterId: null, coverage30dPct: null, normalizedPinball30dPct: null, exceedances30d: null },
        ],
      }),
      history: [],
    });
    const mhHtml = renderToStaticMarkup(
      <ActiveModelPage manifest={MANIFEST} entry={{ ...amEntry, status: "ok" }} snapshot={multiHorizonSnap} onNavigate={() => {}} />,
    );
    expect(mhHtml).toContain('data-horizon-card="1h"');
    expect(mhHtml).toContain('data-horizon-card="1w"');
    expect(mhHtml).toContain('data-horizon-card="1m"');
    expect(mhHtml).toContain("dshw@1");
  });

  it("renders ModelsPage pending state, train_and_verify leaderboard/trace, and Monte Carlo distributions", () => {
    const pendingHtml = renderToStaticMarkup(
      <ModelsPage manifest={MANIFEST} entry={MODELS_ENTRY} snapshot={null} onNavigate={() => {}} />,
    );
    expect(pendingHtml).toContain("Model Performance");
    expect(pendingHtml).toContain("Awaiting first Model Performance snapshot.");
    expect(pendingHtml).toContain("import-external --section models");

    const awaitingSnap = makeSectionSnapshot({
      sectionId: "models", category: "forecasting", title: "Model Performance",
      status: "pending", payload: { awaitingFirstSnapshot: true }, history: [],
    });
    const awaitingHtml = renderToStaticMarkup(
      <ModelsPage manifest={MANIFEST} entry={MODELS_ENTRY} snapshot={awaitingSnap} onNavigate={() => {}} />,
    );
    expect(awaitingHtml).toContain("import-external --section models");

    const trainSnap = makeSectionSnapshot({
      sectionId: "models", category: "forecasting", title: "Model Performance",
      status: "ok",
      payload: makeSampleModelsPayload() as unknown as Readonly<Record<string, unknown>>,
      history: [],
    });
    const trainHtml = renderToStaticMarkup(
      <ModelsPage
        manifest={MANIFEST}
        entry={{ ...MODELS_ENTRY, status: "ok" }}
        snapshot={trainSnap}
        onNavigate={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(trainHtml).toContain('data-run-mode="train_and_verify"');
    expect(trainHtml).toContain("run-train-20261211");
    expect(trainHtml).toContain("nightly_train_verify");
    expect(trainHtml).toContain("2026-12-11 15:00 EST");
    expect(trainHtml).toContain("Timezone: America/New_York");
    expect(trainHtml).toContain('title="2026-12-11T20:00:00Z"');
    expect(trainHtml).not.toContain("(PT)");
    expect(trainHtml).toContain('data-artifact-badge="nightly-margin_v2-20261211"');
    expect(trainHtml).toContain('data-gcs-badge="1"');
    expect(trainHtml).toContain("Forecast vs. Actual — margin_v2 (heatpump:fleet_total)");
    expect(trainHtml).not.toContain('data-exceedance-marker="1"');
    expect(trainHtml).toContain('data-exceedance-strip="1"');
    expect(trainHtml).toContain('data-pinball-mode="step"');
    expect(trainHtml).toContain("Recent Runs History");
    expect(trainHtml).toContain("run-verify-20261210");
    expect(trainHtml).not.toContain("Monte Carlo Trial Distributions");

    const mhModelsSnap = makeSectionSnapshot({
      sectionId: "models", category: "forecasting", title: "Model Performance",
      status: "ok",
      payload: {
        ...makeSampleModelsPayload(),
        horizonSeconds: 3600,
        horizonSlug: "1h",
        skippedModels: [
          { modelAlias: "chronos", modelName: "chronos", modelKind: "direct", horizonSeconds: 604800, reason: "horizon exceeds max" },
        ],
        horizons: [
          { slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "models_1h", dataPath: "data/sections/models_1h.json", status: "ok", generatedAt: "2026-12-11T20:00:00Z", summary: "ok", modelCount: 2, skippedCount: 0, bestModelAlias: "margin_v2" },
          { slug: "1w", horizonSeconds: 604800, label: "1 Week", sectionId: "models_1w", dataPath: "data/sections/models_1w.json", status: "ok", generatedAt: "2026-12-11T20:00:00Z", summary: "ok", modelCount: 1, skippedCount: 1, bestModelAlias: "dshw" },
          { slug: "1m", horizonSeconds: 2592000, label: "1 Month", sectionId: "models_1m", dataPath: "data/sections/models_1m.json", status: "pending", generatedAt: "2026-12-11T20:00:00Z", summary: "pending", modelCount: 0, skippedCount: 0, bestModelAlias: null },
        ],
      } as unknown as Readonly<Record<string, unknown>>,
      history: [],
    });
    const mhModelsHtml = renderToStaticMarkup(
      <ModelsPage manifest={MANIFEST} entry={{ ...MODELS_ENTRY, status: "ok" }} snapshot={mhModelsSnap} onNavigate={() => {}} />,
    );
    expect(mhModelsHtml).toContain('data-horizon-card="1h"');
    expect(mhModelsHtml).toContain('data-horizon-card="1w"');
    expect(mhModelsHtml).toContain('data-horizon-card="1m"');
    expect(mhModelsHtml).toContain('data-horizon-card="compare"');
    expect(mhModelsHtml).toContain('data-skipped-models="1"');
    expect(mhModelsHtml).toContain("horizon exceeds max");
    expect(mhModelsHtml).toContain("Forecast vs. Actual — margin_v2");

    const mcSnap = makeSectionSnapshot({
      sectionId: "models", category: "forecasting", title: "Model Performance",
      status: "ok",
      payload: makeSampleMonteCarloModelsPayload() as unknown as Readonly<Record<string, unknown>>,
      history: [],
    });
    const mcHtml = renderToStaticMarkup(
      <ModelsPage
        manifest={MANIFEST}
        entry={{ ...MODELS_ENTRY, status: "ok" }}
        snapshot={mcSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(mcHtml).toContain('data-run-mode="monte_carlo"');
    expect(mcHtml).toContain("2026-12-11 12:00 PST");
    expect(mcHtml).toContain("Timezone: America/Los_Angeles");
    expect(mcHtml).toContain("Monte Carlo Trial Distributions");
    expect(mcHtml).toContain('data-mc-metric="pinball"');
    expect(mcHtml).toContain('data-mc-metric="coverage"');
    expect(mcHtml).toContain("19/20 (95.0%)");
    expect(mcHtml).toContain("14/20 (70.0%)");
  });

  it("renders OpsHarnessPage pending state and full 4-group operational cockpit", () => {
    const opsEntry = makeManifestEntry({
      id: "ops_harness",
      category: "ops",
      title: "Ops &amp; Harness",
      status: "pending",
      summary: "Awaiting first Ops & Harness snapshot.",
    });
    const pendingHtml = renderToStaticMarkup(
      <OpsHarnessPage
        manifest={MANIFEST}
        entry={opsEntry}
        snapshot={makeSectionSnapshot({
          sectionId: "ops_harness",
          category: "ops",
          title: "Ops & Harness",
          status: "pending",
          payload: { awaitingFirstSnapshot: true },
        })}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(pendingHtml).toContain("Awaiting first Ops");

    const popSnap = makeSectionSnapshot({
      sectionId: "ops_harness",
      category: "ops",
      title: "Ops & Harness",
      status: "ok",
      summary: "7d runs: 5 (80.0% ok) · 30d est. $42.00 · Deploy abcdef0",
      payload: makeSampleOpsHarnessPayload(),
    });
    const html = renderToStaticMarkup(
      <OpsHarnessPage
        manifest={MANIFEST}
        entry={{ ...opsEntry, title: "Ops & Harness", status: "ok" }}
        snapshot={popSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(html).toContain("Issue-Agent");
    expect(html).toContain("Estimated API-Equivalent $");
    expect(html).toContain("Claude Weekly Quota");
    expect(html).toContain("22.5%");
    expect(html).toContain("Auto-Deploy");
    expect(html).toContain("abcdef0");
    expect(html).toContain("Core Workflow Health");
    expect(html).toContain("Unit Tests");
    expect(html).toContain("#119");
  });

  it("renders PipelineHealthPage pending state and full 5-card populated dashboard", () => {
    const pipelineEntry = makeManifestEntry({
      id: "pipeline_health",
      category: "pipeline",
      title: "Data Pipeline Health",
      status: "pending",
      summary: "Awaiting first Data Pipeline Health snapshot.",
    });
    const pendingHtml = renderToStaticMarkup(
      <PipelineHealthPage
        manifest={MANIFEST}
        entry={pipelineEntry}
        snapshot={makeSectionSnapshot({
          sectionId: "pipeline_health",
          category: "pipeline",
          title: "Data Pipeline Health",
          status: "pending",
          payload: { awaitingFirstSnapshot: true },
        })}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(pendingHtml).toContain("Data Pipeline Health");
    expect(pendingHtml).toContain("Awaiting first Data Pipeline Health snapshot.");

    const popSnap = makeSectionSnapshot({
      sectionId: "pipeline_health",
      category: "pipeline",
      title: "Data Pipeline Health",
      status: "ok",
      summary: "2/2 sources healthy · Latest backup 17.5h ago",
      payload: makeSamplePipelineHealthPayload(),
      history: [
        {
          pointId: "2026-12-12-pipeline_health",
          timestamp: "2026-12-12T21:00:00Z",
          metrics: { status: "ok", backupAgeSeconds: 63000 },
        },
      ],
    });
    const html = renderToStaticMarkup(
      <PipelineHealthPage
        manifest={MANIFEST}
        entry={{ ...pipelineEntry, status: "ok" }}
        snapshot={popSnap}
        onNavigate={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(html).toContain("Source Freshness");
    expect(html).toContain("HeatpumpMonitor.org Fleet");
    expect(html).toContain("Reconciled Only");
    expect(html).toContain("5-Minute Completeness (24h / 7d / 30d)");
    expect(html).toContain("30-Day Completeness");
    expect(html).toContain("Reconciliation Parity");
    expect(html).toContain("Recent Ingest");
    expect(html).toContain("GCS Backup Status");
    expect(html).toContain("abcdef012345");
    expect(html).not.toContain("gs://");
  });

  it("hydrates ActiveModelPage and ModelsPage from external trace shards", () => {
    const baseAm = makeSampleActiveModelPayload();
    const fullSeries = (baseAm.series as ReadonlyArray<Record<string, unknown>>)[0];
    const amTracePath = "data/traces/active_model_1h--hp-12345678.json";
    const slimAmPayload = {
      ...baseAm,
      series: [{ ...fullSeries, detail24h: [], hourly30d: [], exceedances30d: [], tracePath: amTracePath }],
    };
    const amSnap = makeSectionSnapshot({
      sectionId: "active_model", category: "forecasting", title: "Active Forecaster",
      status: "ok", payload: slimAmPayload, history: [],
    });
    const amEntry = makeManifestEntry({ id: "active_model", category: "forecasting", title: "Active Forecaster", status: "ok" });
    const loadingHtml = renderToStaticMarkup(
      <ActiveModelPage manifest={MANIFEST} entry={amEntry} snapshot={amSnap} onNavigate={() => {}} traces={{}} />,
    );
    expect(loadingHtml).toContain("Loading series trace data");

    const hydratedHtml = renderToStaticMarkup(
      <ActiveModelPage
        manifest={MANIFEST} entry={amEntry} snapshot={amSnap} onNavigate={() => {}}
        traces={{
          [amTracePath]: {
            seriesId: fullSeries.seriesId, bucketSeconds: 7200,
            detail24h: [], hourly30d: fullSeries.hourly30d,
            exceedances30d: fullSeries.exceedances30d, totalExceedances30d: fullSeries.totalExceedances30d,
            exceedancesTruncated: fullSeries.exceedancesTruncated,
          },
        }}
      />,
    );
    expect(hydratedHtml).toContain("12.4 kW");
    expect(hydratedHtml).not.toContain("Loading series trace data");

    const baseModels = makeSampleModelsPayload();
    const fullTrace = baseModels.traces[0] as unknown as Readonly<Record<string, unknown>>;
    const mTracePath = "data/traces/models_1h--persistence-12345678.json";
    const slimModels = {
      ...baseModels,
      traces: [{ ...fullTrace, detailTail: [], hourly: [], exceedances: [], tracePath: mTracePath }],
    };
    const mSnap = makeSectionSnapshot({
      sectionId: "models", category: "forecasting", title: "Model Performance",
      status: "ok", payload: slimModels, history: [],
    });
    const mEntry = makeManifestEntry({ id: "models", category: "forecasting", title: "Model Performance", status: "ok" });
    const mHtml = renderToStaticMarkup(
      <ModelsPage manifest={MANIFEST} entry={mEntry} snapshot={mSnap} onNavigate={() => {}} traces={{ [mTracePath]: fullTrace }} />,
    );
    expect(mHtml).toContain("<svg");
  });
});
