import { describe, expect, it } from "vitest";
import type { ActiveModelPayload, ActiveModelSeriesPayload } from "../../data/types";
import {
  formatBreachRatio,
  formatMarginPct,
  formatPowerKw,
  pickPowerScale,
} from "./formatters";
import {
  buildBlendedEnvelope,
  buildMultiSeriesTimeline,
  buildSingleSeriesModel,
  buildSuiteKpis,
  computeMarginPct,
  resolveSeriesScale,
} from "./headroomModel";

const BASE_UTC = Date.UTC(2026, 11, 20, 12, 0, 0) / 1000;

function makeWindow(
  windowKey: "1h" | "24h" | "30d",
  coveragePct: number,
  wqlPct: number,
  exceedanceCount: number,
  scoredSlots: number,
) {
  return {
    windowKey,
    windowSeconds: windowKey === "1h" ? 3600 : windowKey === "24h" ? 86400 : 30 * 86400,
    startUtc: BASE_UTC - 86400,
    endUtc: BASE_UTC,
    totalSlots: scoredSlots,
    scoredSlots,
    evaluatedSlots: scoredSlots,
    abstainedSlots: 0,
    missingActualSlots: 0,
    coveredSlots: scoredSlots - exceedanceCount,
    exceedanceCount,
    coveragePct,
    abstentionRatePct: 0,
    meanPinballKw: 0.4,
    normalizedPinballPct: wqlPct,
    meanExcessKw: 10,
    meanExcessPct: 1,
    maxShortfallKw: exceedanceCount > 0 ? 15 : 0,
    meanActualKw: 1000,
  };
}

function makeSeries(
  overrides: Partial<ActiveModelSeriesPayload> = {},
): ActiveModelSeriesPayload {
  return {
    seriesId: "heatpump:fleet_total",
    source: "heatpump",
    level: "total",
    key: null,
    label: "Heatpump Fleet Total",
    shortLabel: "HP",
    latestActualUtc: BASE_UTC,
    referenceMeanActualKw: 1000,
    referenceMeanAbsActualKw: 1000,
    bucketSeconds: 3600,
    windows: {
      "1h": makeWindow("1h", 100, 0.03, 0, 12),
      "24h": makeWindow("24h", 99.65, 0.04, 1, 288),
      "30d": makeWindow("30d", 99.93, 0.036, 6, 8640),
    },
    detail24h: [
      { tsUtc: BASE_UTC - 3600, actualKw: 920, forecastKw: 1000, forecasterId: "lgbm_v2", isExceedance: false },
      { tsUtc: BASE_UTC - 1800, actualKw: 1025, forecastKw: 1000, forecasterId: "lgbm_v2", isExceedance: true },
    ],
    hourly30d: [
      {
        bucketStartUtc: BASE_UTC - 86400,
        actualMinKw: 800,
        actualMeanKw: 900,
        actualMaxKw: 950,
        forecastAtMaxActualKw: 1000,
        forecastMeanKw: 990,
        forecasterId: "lgbm_v2",
        exceedanceCount: 0,
        abstainedCount: 0,
        slotCount: 12,
      },
      {
        bucketStartUtc: BASE_UTC - 43200,
        actualMinKw: 880,
        actualMeanKw: 980,
        actualMaxKw: 1030,
        forecastAtMaxActualKw: 1000,
        forecastMeanKw: 995,
        forecasterId: "lgbm_v2",
        exceedanceCount: 2,
        abstainedCount: 0,
        slotCount: 12,
      },
    ],
    exceedances30d: [],
    totalExceedances30d: 2,
    exceedancesTruncated: false,
    ...overrides,
  };
}

function makeActivePayload(
  series: readonly ActiveModelSeriesPayload[],
  overrides: Partial<ActiveModelPayload> = {},
): ActiveModelPayload {
  return {
    schemaVersion: 1,
    timezone: "America/Los_Angeles",
    horizonSeconds: 3600,
    horizonSlug: "1h",
    targetQuantile: 0.999,
    windowDays: 30,
    asOfUtc: BASE_UTC,
    objective: {
      name: "pinball_q999",
      quantile: 0.999,
      shortfallWeight: 0.999,
      excessWeight: 0.001,
      ratioLabel: "999:1",
      unit: "kW",
      lowerIsBetter: true,
    },
    activeForecaster: {
      forecasterId: "lgbm_v2",
      modelName: "lgbm",
      modelVersion: "2.0",
      effectiveFromUtc: BASE_UTC - 86400,
      effectiveFromPacific: "2026-12-19T04:00:00-08:00",
      recordedAtUtc: BASE_UTC - 86400,
      artifactId: "art-lgbm-v2",
      reason: "promotion",
    },
    timeline: [],
    series,
    ...overrides,
  };
}

describe("formatters physical power scaling", () => {
  it("scales kW, MW, and GW cleanly without 4.5M kW artifacts", () => {
    expect(formatPowerKw(842.4)).toBe("842 kW");
    expect(formatPowerKw(42.56)).toBe("42.6 kW");
    expect(formatPowerKw(4_500)).toBe("4.50 MW");
    expect(formatPowerKw(125_400)).toBe("125.4 MW");
    expect(formatPowerKw(4_500_000)).toBe("4.50 GW");
    expect(formatPowerKw(-2_500)).toBe("-2.50 MW");
    expect(formatPowerKw(null)).toBe("—");
    expect(pickPowerScale([500, 1500]).unit).toBe("MW");
    expect(pickPowerScale([500, 2_000_000]).unit).toBe("GW");
    expect(formatMarginPct(1.35)).toBe("+1.35%");
    expect(formatMarginPct(-4.2)).toBe("-4.20%");
    expect(formatBreachRatio(3, 8640)).toBe("3 / 8,640");
    expect(formatBreachRatio(3, null)).toBe("3 breaches");
  });
});

describe("signed-load-safe headroom engine", () => {
  it("handles signed and zero-mean loads without division by zero", () => {
    const signedSeries = makeSeries({
      seriesId: "solar:net_load",
      shortLabel: "NET",
      referenceMeanActualKw: 0,
      referenceMeanAbsActualKw: 200,
    });
    expect(resolveSeriesScale(signedSeries)).toBe(200);
    expect(computeMarginPct(-50, -30, 200)).toBe(-10);
    expect(computeMarginPct(-10, -30, 200)).toBe(10);
    expect(computeMarginPct(100, 90, 0)).toBeNull();
    expect(computeMarginPct(100, 90, -50)).toBeNull();

    const zeroSeries = makeSeries({
      referenceMeanActualKw: 0,
      referenceMeanAbsActualKw: null,
      detail24h: [],
      hourly30d: [],
    });
    expect(resolveSeriesScale(zeroSeries)).toBeNull();
  });

  it("computes blended envelope client-side and falls back to headroom30d when traces are empty", () => {
    const s1 = makeSeries();
    const s2 = makeSeries({
      seriesId: "nz_emi:total:NZ",
      shortLabel: "NZ",
      referenceMeanAbsActualKw: 5000,
      hourly30d: [
        {
          bucketStartUtc: BASE_UTC - 86400,
          actualMinKw: 4000,
          actualMeanKw: 4500,
          actualMaxKw: 4700,
          forecastAtMaxActualKw: 5000,
          forecastMeanKw: 4950,
          forecasterId: "lgbm_v2",
          exceedanceCount: 0,
          abstainedCount: 0,
          slotCount: 12,
        },
        {
          bucketStartUtc: BASE_UTC - 43200,
          actualMinKw: 4200,
          actualMeanKw: 4600,
          actualMaxKw: 4900,
          forecastAtMaxActualKw: 5000,
          forecastMeanKw: 4980,
          forecasterId: "lgbm_v2",
          exceedanceCount: 0,
          abstainedCount: 0,
          slotCount: 12,
        },
      ],
    });
    const payload = makeActivePayload([s1, s2]);
    const env = buildBlendedEnvelope(payload, [s1, s2], "30d");
    expect(env).toHaveLength(2);
    expect(env[0].maxMarginPct).toBeCloseTo(-5, 3);
    expect(env[1].maxMarginPct).toBeCloseTo(3, 3);
    expect(env[1].tightestLabel).toBe("HP");
    expect(env[1].breachingLabels).toEqual(["HP"]);

    const slimSeries = [makeSeries({ hourly30d: [], detail24h: [] })];
    const fallbackPayload = makeActivePayload(slimSeries, {
      headroom30d: [
        {
          bucketStartUtc: BASE_UTC - 43200,
          minMarginPct: -8.5,
          medianMarginPct: -4.0,
          maxMarginPct: 1.25,
          exceedanceCount: 1,
          seriesCount: 9,
        },
      ],
    });
    const fbEnv = buildBlendedEnvelope(fallbackPayload, slimSeries, "30d");
    expect(fbEnv).toHaveLength(1);
    expect(fbEnv[0].maxMarginPct).toBe(1.25);
    expect(fbEnv[0].seriesCount).toBe(9);
  });

  it("builds coupled suite KPIs, multi-series margin timeline, and single-series pinball model", () => {
    const s1 = makeSeries();
    const s2 = makeSeries({
      seriesId: "ercot:total",
      shortLabel: "ERCOT",
      referenceMeanAbsActualKw: 40_000_000,
      windows: {
        "1h": makeWindow("1h", 100, 0.04, 0, 12),
        "24h": makeWindow("24h", 99.3, 0.06, 2, 288),
        "30d": makeWindow("30d", 99.82, 0.05, 16, 8640),
      },
      hourly30d: [
        {
          bucketStartUtc: BASE_UTC - 43200,
          actualMinKw: 35_000_000,
          actualMeanKw: 38_000_000,
          actualMaxKw: 41_000_000,
          forecastAtMaxActualKw: 40_000_000,
          forecastMeanKw: 40_000_000,
          forecasterId: "lgbm_v2",
          exceedanceCount: 1,
          abstainedCount: 0,
          slotCount: 12,
        },
      ],
    });
    const payload = makeActivePayload([s1, s2]);
    const env = buildBlendedEnvelope(payload, [s1, s2], "30d");
    const kpis = buildSuiteKpis(payload, [s1, s2], [s1.seriesId, s2.seriesId], env, "30d", 0.08);
    expect(kpis.totalBreaches).toBe(22);
    expect(kpis.totalSlots).toBe(17280);
    expect(kpis.worstSeries?.shortLabel).toBe("ERCOT");
    expect(kpis.deltaVsPersistencePct).not.toBeNull();
    expect(kpis.deltaVsPersistencePct!).toBeLessThan(0);

    const multi = buildMultiSeriesTimeline([s1, s2], [s1.seriesId, s2.seriesId], "30d", BASE_UTC);
    expect(multi.timestamps.length).toBeGreaterThan(0);
    expect(multi.seriesMeta).toHaveLength(2);
    expect(multi.contributions[1].peakLoadKw).toBe(41_000_000);

    const persMap = new Map<number, number>([[BASE_UTC - 3600, 990]]);
    const single = buildSingleSeriesModel(s1, "24h", BASE_UTC, 0.999, false, persMap);
    expect(single.points).toHaveLength(2);
    expect(single.points[0].persistenceKw).toBe(990);
    expect(single.points[1].isBreach).toBe(true);
    expect(single.points[1].shortfallKw).toBeGreaterThan(0);
  });
});
