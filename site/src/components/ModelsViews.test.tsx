import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleModelsPayload } from "../testing/fixtures";
import {
  DEFAULT_SORT_DIR,
  aggregateLeaderboardByModel,
  filterBySlice,
  findTracesForModel,
  formatHorizonLabel,
  resolveSelectedModelAlias,
  shortSeriesLabel,
  sortLeaderboard,
} from "./modelsLeaderboard";
import { buildOverlayTraceChartModel, computePeakAbsActual } from "./modelsTraceModel";
import { ModelsCompareMatrixCard, ModelsHorizonSelector, SkippedModelsCard } from "./ModelsHorizonViews";
import { ModelsLeaderboardCard, ModelsTracePanel, RecentRunsCard } from "./ModelsViews";

describe("modelsLeaderboard helpers", () => {
  const payload = makeSampleModelsPayload();

  it("filters rows by horizon and quantile and formats labels", () => {
    const all = filterBySlice(payload.leaderboard, { horizonSeconds: null, targetQuantile: null });
    expect(all).toHaveLength(3);

    const byHorizon = filterBySlice(payload.leaderboard, { horizonSeconds: 3600, targetQuantile: 0.999 });
    expect(byHorizon).toHaveLength(2);
    expect(formatHorizonLabel(3600)).toBe("1h");
    expect(formatHorizonLabel(1800)).toBe("30m");
    expect(shortSeriesLabel("heatpump:fleet_total")).toBe("HP");
    expect(shortSeriesLabel("nz_emi:total:NZ")).toBe("NZ");
    expect(shortSeriesLabel("nz_emi/region/West Coast (Westpower)")).toBe("NZ: West Coast");
    expect(shortSeriesLabel("nz_emi/region/Bay of Islands (Top Energy)")).toBe("NZ: Bay of Islands");
    expect(shortSeriesLabel("ercot/zone/NORTH")).toBe("ERCOT: NORTH");
    expect(shortSeriesLabel("uk_grid:demand")).toBe("UK");
  });

  it("aggregates model rows with geometric-mean cross-series wQL, equal-weighted skill/coverage, and per-series breakdown", () => {
    const rows = aggregateLeaderboardByModel(payload.leaderboard);
    expect(rows).toHaveLength(2);
    const margin = rows.find((r) => r.modelAlias === "margin_v2")!;
    expect(margin.normalizedPinballPct).toBeCloseTo(Math.sqrt(0.038 * 0.049), 6);
    expect(margin.pinballSkillScore).toBeCloseTo((0.38 + 0.25) / 2, 6);
    expect(margin.coveragePct).toBeCloseTo((99.94 + 99.85) / 2, 6);
    expect(margin.exceedanceCount).toBe(3);
    expect(margin.seriesBreakdown.map((s) => s.shortLabel)).toEqual(["HP", "NZ"]);
    expect(margin.savedArtifacts.map((a) => a.artifactId)).toEqual([
      "nightly-margin_v2-20261211",
      "nightly-margin_v2-nz",
    ]);

    const baseEntry = payload.leaderboard[0];
    const zeroRows = aggregateLeaderboardByModel([
      { ...baseEntry, seriesId: "heatpump:fleet_total", modelAlias: "zero_nz", normalizedPinballPct: 0.2 },
      { ...baseEntry, seriesId: "nz_emi:total:NZ", modelAlias: "zero_nz", normalizedPinballPct: 0 },
    ]);
    expect(zeroRows[0].normalizedPinballPct).toBe(0);

    const scaleRows = aggregateLeaderboardByModel([
      { ...baseEntry, seriesId: "heatpump:fleet_total", modelAlias: "hp_impr", normalizedPinballPct: 0.18 },
      { ...baseEntry, seriesId: "nz_emi:total:NZ", modelAlias: "hp_impr", normalizedPinballPct: 0.01 },
      { ...baseEntry, seriesId: "heatpump:fleet_total", modelAlias: "nz_impr", normalizedPinballPct: 0.2 },
      { ...baseEntry, seriesId: "nz_emi:total:NZ", modelAlias: "nz_impr", normalizedPinballPct: 0.009 },
    ]);
    const hpImpr = scaleRows.find((r) => r.modelAlias === "hp_impr")!;
    const nzImpr = scaleRows.find((r) => r.modelAlias === "nz_impr")!;
    expect(hpImpr.normalizedPinballPct).toBeCloseTo(Math.sqrt(0.18 * 0.01), 10);
    expect(hpImpr.normalizedPinballPct).toBeCloseTo(nzImpr.normalizedPinballPct!, 10);
  });

  it("sorts by combined wQL, coverage, runtime, and places nulls last in both directions", () => {
    const rows = [
      ...aggregateLeaderboardByModel(payload.leaderboard),
      {
        ...aggregateLeaderboardByModel(payload.leaderboard)[0],
        modelAlias: "abstained_model",
        normalizedPinballPct: null,
        coveragePct: null,
      },
    ];
    const ascWql = sortLeaderboard(rows, "normalizedPinballPct", DEFAULT_SORT_DIR.normalizedPinballPct);
    expect(ascWql.map((r) => r.modelAlias)).toEqual(["margin_v2", "persistence", "abstained_model"]);

    const descWql = sortLeaderboard(rows, "normalizedPinballPct", "desc");
    expect(descWql.map((r) => r.modelAlias)).toEqual(["persistence", "margin_v2", "abstained_model"]);

    const descCov = sortLeaderboard(rows, "coveragePct", DEFAULT_SORT_DIR.coveragePct);
    expect(descCov.map((r) => r.modelAlias)).toEqual(["margin_v2", "persistence", "abstained_model"]);

    const ascRuntime = sortLeaderboard(rows.slice(0, 2), "runtimeSeconds", "asc");
    expect(ascRuntime.map((r) => r.modelAlias)).toEqual(["persistence", "margin_v2"]);
  });

  it("resolves selected model alias and returns all traces for that model", () => {
    const rows = aggregateLeaderboardByModel(payload.leaderboard);
    expect(resolveSelectedModelAlias(rows, payload.traces, "margin_v2")).toBe("margin_v2");
    expect(resolveSelectedModelAlias(rows, payload.traces, "missing")).toBe("margin_v2");
    expect(resolveSelectedModelAlias(rows, [], "margin_v2")).toBeNull();
    expect(findTracesForModel(payload.traces, "margin_v2")).toHaveLength(1);
    expect(findTracesForModel(payload.traces, null)).toHaveLength(0);
  });
});

describe("modelsTraceModel overlay normalization", () => {
  const payload = makeSampleModelsPayload();

  it("normalizes each series independently by its max absolute actual load", () => {
    const traceA = payload.traces[0];
    const traceB = {
      ...traceA,
      seriesId: "nz_emi:total:NZ",
      detailTail: traceA.detailTail.map((p) => ({
        ...p,
        actualKw: p.actualKw === null ? null : p.actualKw * 5000,
        forecastKw: p.forecastKw === null ? null : p.forecastKw * 5000,
      })),
    };
    const peakA = computePeakAbsActual(traceA, "detail");
    const peakB = computePeakAbsActual(traceB, "detail");
    expect(peakA).toBeGreaterThan(0);
    expect(peakB).toBeCloseTo(peakA! * 5000, 3);

    const model = buildOverlayTraceChartModel(
      [traceA, traceB],
      "detail",
      new Map([["heatpump:fleet_total", "var(--series-0)"], ["nz_emi:total:NZ", "var(--series-1)"]]),
      "America/Los_Angeles",
    );
    expect(model.hasData).toBe(true);
    expect(model.endUtc).toBeGreaterThan(model.startUtc);
    expect(model.curves).toHaveLength(2);
    expect(model.curves[0].actualPath).toBe(model.curves[1].actualPath);
    expect(model.yTicks[model.yTicks.length - 1].label).toContain("%");
  });
});

describe("ModelsViews components", () => {
  const payload = makeSampleModelsPayload();

  it("renders ModelsLeaderboardCard with one row per model, per-series pills, and artifact badges", () => {
    const rows = aggregateLeaderboardByModel(payload.leaderboard);
    const availableModels = new Set(payload.traces.map((t) => t.modelAlias));
    const html = renderToStaticMarkup(
      <ModelsLeaderboardCard
        rows={rows}
        sortKey="normalizedPinballPct"
        sortDir="asc"
        onSort={() => {}}
        selectedModelAlias="margin_v2"
        availableModelAliases={availableModels}
        onSelectModel={() => {}}
      />,
    );
    expect(html).toContain('aria-sort="ascending"');
    expect(html).toContain("Combined wQL (%)");
    expect(html).toContain("geometric-mean wQL across series");
    expect(html).toContain("Per-Series Coverage");
    expect(html).toContain('data-model-row="margin_v2"');
    expect(html).toContain('data-model-row="persistence"');
    expect(html).toContain('data-series-pill="heatpump:fleet_total"');
    expect(html).toContain('data-series-pill="nz_emi:total:NZ"');
    expect(html).toContain("HP 99.94%");
    expect(html).toContain("NZ 99.85%");
    expect(html).toContain('data-artifact-badge="nightly-margin_v2-20261211"');
    expect(html).toContain('data-gcs-badge="1"');
    expect(html).toContain('data-artifact-badge="nightly-margin_v2-nz"');
    expect(html).toContain("row--selected");
    expect(html).toContain("row--clickable");
    expect(html).toContain("num--strong");
    expect(html).toContain("quantile_margin v2.0.0");
    expect(html).not.toContain(">persistence v1<");
  });

  it("renders ModelsTracePanel in single-series kW mode and multi-series normalized overlay mode", () => {
    const trace = payload.traces[0];
    const detailHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/New_York"
      />,
    );
    expect(detailHtml).toContain("5m Actual");
    expect(detailHtml).toContain("Persistence Baseline");
    expect(detailHtml).toContain("Axis in local time (America/New_York)");
    expect(detailHtml).toContain("2026-12-11 14:30 EST");
    expect(detailHtml).not.toContain("Pacific Time");
    expect(detailHtml).not.toContain('data-exceedance-marker="1"');
    expect(detailHtml).not.toContain("Exceedance (actual &gt; forecast)");
    expect(detailHtml).not.toContain("legend-dot--err");
    expect(detailHtml).not.toContain("All Series (Overlay)");

    const truncTrace = { ...trace, totalExceedances: 312, exceedancesTruncated: true };
    const hourlyHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[truncTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="hourly"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(hourlyHtml).toContain("Hourly Peak Actual");
    expect(hourlyHtml).toContain("Hourly Min–Max Band");
    expect(hourlyHtml).not.toContain('data-exceedance-marker="1"');
    expect(hourlyHtml).not.toContain("Showing top");

    const secondSeriesTrace = { ...trace, seriesId: "nz_emi:total:NZ" };
    const overlayHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, secondSeriesTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(overlayHtml).toContain("All Series (Overlay)");
    expect(overlayHtml).toContain("Normalized (% of series max actual)");
    expect(overlayHtml).toContain('data-overlay-chart="1"');
    expect(overlayHtml).not.toContain('data-exceedance-marker="1"');
    expect(overlayHtml).not.toContain("pill pill--err");
    expect(overlayHtml).toContain('data-overlay-series="heatpump:fleet_total"');
    expect(overlayHtml).toContain('data-overlay-series="nz_emi:total:NZ"');
    expect(overlayHtml).toContain('data-overlay-toggle="heatpump:fleet_total"');
    expect(overlayHtml).toContain("% peak");
    expect(overlayHtml).toContain("Exceedance Strips (untruncated):");
    expect(overlayHtml).toContain('data-exceedance-strip-series="heatpump:fleet_total"');
    expect(overlayHtml).toContain('data-exceedance-strip-series="nz_emi:total:NZ"');
    expect(overlayHtml).toContain("Combined wQL (τ=0.999):");
    expect(overlayHtml).toContain('data-pinball-mode="step"');
    expect(overlayHtml).toContain("Shortfall Cost");
    expect(overlayHtml).toContain("Excess Cost");
    expect(overlayHtml.indexOf(">Per-5m</button>")).toBeGreaterThan(-1);
    expect(overlayHtml.indexOf(">Per-5m</button>")).toBeLessThan(overlayHtml.indexOf(">Cumulative</button>"));

    const zeroErrorNzTrace = {
      ...secondSeriesTrace,
      detailTail: secondSeriesTrace.detailTail.map((p) => ({
        ...p,
        actualKw: p.actualKw === null ? null : p.actualKw * 5000,
        forecastKw: p.actualKw === null ? null : p.actualKw * 5000,
        isExceedance: false,
      })),
    };
    const bothOverlayHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, zeroErrorNzTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    const hiddenNzHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, zeroErrorNzTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
        initialHiddenSeries={["nz_emi:total:NZ"]}
      />,
    );
    expect(hiddenNzHtml).toContain('data-exceedance-strip-series="heatpump:fleet_total"');
    expect(hiddenNzHtml).not.toContain('data-exceedance-strip-series="nz_emi:total:NZ"');
    const extractWql = (markup: string): string => {
      const m = markup.match(/Combined wQL \(τ=0\.999\): <strong class="mono">([^<]+)<\/strong>/);
      return m ? m[1] : "";
    };
    expect(extractWql(bothOverlayHtml)).not.toBe("");
    expect(extractWql(hiddenNzHtml)).not.toBe("");
    expect(extractWql(hiddenNzHtml)).not.toBe(extractWql(bothOverlayHtml));

    const allHiddenHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, secondSeriesTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
        initialHiddenSeries={["heatpump:fleet_total", "nz_emi:total:NZ"]}
      />,
    );
    expect(allHiddenHtml).toContain("No trace points available in this view mode.");
    expect(allHiddenHtml).not.toContain('data-exceedance-strip="1"');
    expect(allHiddenHtml).not.toContain('data-pinball-chart="1"');

    const overlayHourlyHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, secondSeriesTrace]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="hourly"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(overlayHourlyHtml).toContain("estimated from hourly buckets");
    expect(overlayHourlyHtml.indexOf(">Hourly</button>")).toBeGreaterThan(-1);
    expect(overlayHourlyHtml.indexOf(">Hourly</button>")).toBeLessThan(overlayHourlyHtml.indexOf(">Cumulative</button>"));

    const singleFromMultiHtml = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace, secondSeriesTrace]}
        selectedSeriesId="nz_emi:total:NZ"
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="America/Los_Angeles"
      />,
    );
    expect(singleFromMultiHtml).toContain("All Series (Overlay)");
    expect(singleFromMultiHtml).toContain("Forecast vs. Actual — margin_v2 (nz_emi:total:NZ)");
    expect(singleFromMultiHtml).not.toContain('data-overlay-chart="1"');
  });

  it("renders RecentRunsCard with local timestamps, UTC tooltips, and best-model metrics", () => {
    const html = renderToStaticMarkup(<RecentRunsCard runs={payload.recentRuns} timeZone="America/New_York" />);
    expect(html).toContain("Recent Runs History");
    expect(html).toContain("<th>Completed</th>");
    expect(html).not.toContain("(PT)");
    expect(html).toContain("run-train-20261211");
    expect(html).toContain("run-verify-20261210");
    expect(html).toContain("2026-12-11 15:00 EST");
    expect(html).toContain('title="2026-12-11T20:00:00Z"');
    expect(html).toContain("0.310 kW");
    expect(html).toContain("99.94%");

    const pacificHtml = renderToStaticMarkup(<RecentRunsCard runs={payload.recentRuns} timeZone="America/Los_Angeles" />);
    expect(pacificHtml).toContain("2026-12-11 12:00 PST");
  });

  it("renders stale badge and partial-run warning for carried-forward models", () => {
    const partialRun = {
      ...payload.latestRun,
      runId: "run-partial-20261216",
      subsetStartUtc: 1796500000,
      subsetEndUtc: 1797200000,
      failedModels: ["persistence"],
    };
    const entries = payload.leaderboard.map((e) =>
      e.modelAlias === "persistence"
        ? { ...e, runId: "run-old-20261214", subsetStartUtc: 1796000000, subsetEndUtc: 1796900000 }
        : { ...e, runId: partialRun.runId, subsetStartUtc: partialRun.subsetStartUtc, subsetEndUtc: partialRun.subsetEndUtc },
    );
    const rows = aggregateLeaderboardByModel(entries, partialRun);
    expect(rows.find((r) => r.modelAlias === "persistence")?.isStale).toBe(true);
    expect(rows.find((r) => r.modelAlias === "margin_v2")?.isStale).toBe(false);
    const html = renderToStaticMarkup(
      <ModelsLeaderboardCard
        rows={rows}
        sortKey="normalizedPinballPct"
        sortDir="asc"
        onSort={() => {}}
        selectedModelAlias={null}
        availableModelAliases={new Set()}
        onSelectModel={() => {}}
        failedModels={partialRun.failedModels}
      />,
    );
    expect(html).toContain('data-stale-badge="persistence"');
    expect(html).not.toContain('data-stale-badge="margin_v2"');
    expect(html).toContain('data-stale-warning="1"');
    expect(html).toContain("Failed in latest run: persistence");
  });

  it("renders 4-card horizon selector, skippedModels disclosure, and cross-horizon compare matrix", () => {
    expect(formatHorizonLabel(604_800)).toBe("1w");
    expect(formatHorizonLabel(2_592_000)).toBe("1m");
    const horizons = [
      { slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "models_1h", dataPath: "data/sections/models_1h.json", status: "ok" as const, generatedAt: "2026-12-11T20:00:00Z", summary: "ok", modelCount: 2, skippedCount: 0, bestModelAlias: "margin_v2" },
      { slug: "1w", horizonSeconds: 604800, label: "1 Week", sectionId: "models_1w", dataPath: "data/sections/models_1w.json", status: "ok" as const, generatedAt: "2026-12-11T20:00:00Z", summary: "ok", modelCount: 1, skippedCount: 1, bestModelAlias: "persistence" },
    ];
    const selHtml = renderToStaticMarkup(
      <ModelsHorizonSelector horizons={horizons} selectedView="1h" onSelectHorizon={() => {}} onSelectCompare={() => {}} />,
    );
    expect(selHtml).toContain('data-horizon-card="1h"');
    expect(selHtml).toContain('data-horizon-card="1w"');
    expect(selHtml).toContain('data-horizon-card="compare"');
    expect(selHtml).toContain("Leader: margin_v2");

    const skipped = [{ modelAlias: "chronos", modelName: "chronos", modelKind: "direct" as const, horizonSeconds: 604800, reason: "exceeds max" }];
    const skipHtml = renderToStaticMarkup(<SkippedModelsCard skippedModels={skipped} />);
    expect(skipHtml).toContain('data-skipped-models="1"');
    expect(skipHtml).toContain("chronos");
    expect(skipHtml).toContain("exceeds max");

    const w1Payload = { ...payload, skippedModels: skipped };
    const matrixHtml = renderToStaticMarkup(
      <ModelsCompareMatrixCard horizons={horizons} payloadsBySlug={{ "1h": payload, "1w": w1Payload }} />,
    );
    expect(matrixHtml).toContain('data-compare-matrix="1"');
    expect(matrixHtml).toContain("margin_v2");
    expect(matrixHtml).toContain("chronos");
    expect(matrixHtml).toContain("skipped");
    expect(matrixHtml).toContain("best");
  });
});
