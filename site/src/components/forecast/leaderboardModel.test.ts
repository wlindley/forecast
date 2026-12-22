import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ModelsLeaderboardEntry } from "../../data/types";
import { ForecastLeaderboard } from "./ForecastLeaderboard";
import { buildForecastLeaderboard, sortForecastLeaderboard } from "./leaderboardModel";

function makeEntry(overrides: Partial<ModelsLeaderboardEntry>): ModelsLeaderboardEntry {
  return {
    modelAlias: "alpha",
    modelName: "alpha",
    modelVersion: "1",
    modelKind: "direct",
    seriesId: "heatpump/fleet_total",
    horizonSeconds: 3600,
    targetQuantile: 0.999,
    meanPinballKw: 0.5,
    normalizedPinballPct: 0.05,
    pinballSkillScore: 0.4,
    fallbackPinballKw: null,
    coveragePct: 99.9,
    exceedanceCount: 1,
    exceedanceRatePct: 0.1,
    meanExcessKw: 200,
    meanShortfallKw: 0.1,
    maxShortfallKw: 150,
    abstentionRatePct: 0,
    maeKw: 200,
    rmseKw: 220,
    meanBiasKw: 199.9,
    evaluatedSlots: 1000,
    abstainedSlots: 0,
    totalSlots: 1000,
    fitSeconds: 1,
    predictSeconds: 0.5,
    peakRssMb: 64,
    foldCount: 1,
    evaluatedUtc: 1797915600,
    savedArtifact: null,
    monteCarlo: null,
    ...overrides,
  };
}

describe("buildForecastLeaderboard over-forecast and exceedance metrics", () => {
  it("derives scale-free Over-Fcst %, worst-series Max Exc %, and Exceedance Loss Share %", () => {
    const entries = [
      makeEntry({ modelAlias: "conservative", seriesId: "heatpump/fleet_total", meanPinballKw: 0.5, normalizedPinballPct: 0.05, meanExcessKw: 400, meanShortfallKw: 0.1, maxShortfallKw: 100 }),
      makeEntry({ modelAlias: "conservative", seriesId: "nz_emi/total/NZ", meanPinballKw: 500, normalizedPinballPct: 0.05, meanExcessKw: 200_000, meanShortfallKw: 100, maxShortfallKw: 300_000 }),
      makeEntry({ modelAlias: "tight", seriesId: "heatpump/fleet_total", meanPinballKw: 1.0, normalizedPinballPct: 0.1, meanExcessKw: 50, meanShortfallKw: 0.95, maxShortfallKw: 600 }),
    ];
    const rows = buildForecastLeaderboard(entries, undefined, "conservative");
    const cons = rows.find((r) => r.modelAlias === "conservative")!;
    const tight = rows.find((r) => r.modelAlias === "tight")!;

    expect(cons.overForecastPct).toBeCloseTo(30, 5);
    expect(cons.maxExceedancePct).toBeCloseTo(30, 5);
    expect(cons.exceedanceLossSharePct).toBeCloseTo(19.98, 2);

    expect(tight.overForecastPct).toBeCloseTo(5, 5);
    expect(tight.maxExceedancePct).toBeCloseTo(60, 5);
    expect(tight.exceedanceLossSharePct).toBeCloseTo(94.905, 2);

    const byOver = sortForecastLeaderboard(rows, "overForecastPct", "asc");
    expect(byOver.map((r) => r.modelAlias)).toEqual(["tight", "conservative"]);
    const byMaxExc = sortForecastLeaderboard(rows, "maxExceedancePct", "asc");
    expect(byMaxExc.map((r) => r.modelAlias)).toEqual(["conservative", "tight"]);
  });

  it("renders Over-Fcst %, exceedance loss share, and Max Exc % columns in ForecastLeaderboard", () => {
    const rows = buildForecastLeaderboard(
      [makeEntry({ modelAlias: "chronos", meanPinballKw: 0.5, normalizedPinballPct: 0.05, meanExcessKw: 223, meanShortfallKw: 0.095, maxShortfallKw: 178 })],
      undefined,
      "chronos",
    );
    const html = renderToStaticMarkup(
      createElement(ForecastLeaderboard, {
        horizon: "1h",
        rows,
        sortKey: "normalizedPinballPct",
        sortDir: "asc",
        selectedModelAlias: "chronos",
        compareA: "chronos",
        compareB: null,
        onSort: () => undefined,
        onSelectModel: () => undefined,
        onSetCompareA: () => undefined,
        onSetCompareB: () => undefined,
        onOpenMobileCompare: () => undefined,
      }),
    );
    expect(html).toContain("Over-Fcst %");
    expect(html).toContain("Max Exc %");
    expect(html).toContain("+22.3%");
    expect(html).toContain("19% exc");
    expect(html).toContain("17.8%");
  });
});
