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

describe("buildForecastLeaderboard over-forecast metric", () => {
  it("derives scale-free Over-Fcst % and sorts by it", () => {
    const entries = [
      makeEntry({ modelAlias: "conservative", seriesId: "heatpump/fleet_total", meanPinballKw: 0.5, normalizedPinballPct: 0.05, meanExcessKw: 400 }),
      makeEntry({ modelAlias: "conservative", seriesId: "nz_emi/total/NZ", meanPinballKw: 500, normalizedPinballPct: 0.05, meanExcessKw: 200_000 }),
      makeEntry({ modelAlias: "tight", seriesId: "heatpump/fleet_total", meanPinballKw: 1.0, normalizedPinballPct: 0.1, meanExcessKw: 50 }),
    ];
    const rows = buildForecastLeaderboard(entries, undefined, "conservative");
    const cons = rows.find((r) => r.modelAlias === "conservative")!;
    const tight = rows.find((r) => r.modelAlias === "tight")!;

    expect(cons.overForecastPct).toBeCloseTo(30, 5);
    expect(tight.overForecastPct).toBeCloseTo(5, 5);

    const byOver = sortForecastLeaderboard(rows, "overForecastPct", "asc");
    expect(byOver.map((r) => r.modelAlias)).toEqual(["tight", "conservative"]);
  });

  it("renders Over-Fcst % without Max Exc % or exceedance loss share in ForecastLeaderboard", () => {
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
    expect(html).toContain("+22.3%");
    expect(html).not.toContain("Max Exc %");
    expect(html).not.toContain("% exc");
  });
});
