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

describe("modelsLeaderboard helpers", () => {
  const payload = makeSampleModelsPayload();

  it("filters rows by horizon and quantile and formats labels", () => {
    const all = filterBySlice(payload.leaderboard, { horizonSeconds: null, targetQuantile: null });
    expect(all).toHaveLength(3);

    const byHorizon = filterBySlice(payload.leaderboard, { horizonSeconds: 3600, targetQuantile: 0.999 });
    expect(byHorizon).toHaveLength(2);
    expect(formatHorizonLabel(3600)).toBe("1h");
    expect(formatHorizonLabel(1800)).toBe("30m");
    expect(formatHorizonLabel(604_800)).toBe("1w");
    expect(formatHorizonLabel(2_592_000)).toBe("1m");
    expect(shortSeriesLabel("heatpump:fleet_total")).toBe("HP");
    expect(shortSeriesLabel("nz_emi:total:NZ")).toBe("NZ");
    expect(shortSeriesLabel("nz_emi/region/West Coast (Westpower)")).toBe("NZ: West Coast");
    expect(shortSeriesLabel("nz_emi/region/Bay of Islands (Top Energy)")).toBe("NZ: Bay of Islands");
    expect(shortSeriesLabel("nyiso/total/NYCA")).toBe("NYISO");
    expect(shortSeriesLabel("nyiso/zone/N.Y.C.")).toBe("NYISO: N.Y.C.");
    expect(shortSeriesLabel("nyiso/zone/HUD VL")).toBe("NYISO: HUD VL");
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

  it("resolves selected model alias, returns traces, and flags carried-forward stale models", () => {
    const rows = aggregateLeaderboardByModel(payload.leaderboard);
    expect(resolveSelectedModelAlias(rows, payload.traces, "margin_v2")).toBe("margin_v2");
    expect(resolveSelectedModelAlias(rows, payload.traces, "missing")).toBe("margin_v2");
    expect(resolveSelectedModelAlias(rows, [], "margin_v2")).toBeNull();
    expect(findTracesForModel(payload.traces, "margin_v2")).toHaveLength(1);
    expect(findTracesForModel(payload.traces, null)).toHaveLength(0);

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
    const staleRows = aggregateLeaderboardByModel(entries, partialRun);
    expect(staleRows.find((r) => r.modelAlias === "persistence")?.isStale).toBe(true);
    expect(staleRows.find((r) => r.modelAlias === "margin_v2")?.isStale).toBe(false);
  });
});
