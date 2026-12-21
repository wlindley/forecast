import { describe, expect, it } from "vitest";
import { SchemaValidationError } from "./types";
import { parseActiveModelPayload } from "./validators";

export function makeSampleActiveModelPayload(
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  const asOfUtc = Date.UTC(2026, 10, 14, 16, 0, 0) / 1000;
  const sat1Utc = Date.UTC(2026, 9, 17, 7, 0, 0) / 1000;
  const sat2Utc = Date.UTC(2026, 10, 7, 8, 0, 0) / 1000;
  const entry1 = {
    forecasterId: "persistence@1",
    modelName: "persistence",
    modelVersion: "1",
    effectiveFromUtc: sat1Utc,
    effectiveFromPacific: "2026-10-17T00:00:00-07:00",
    recordedAtUtc: sat1Utc,
    artifactId: null,
    reason: "Initial canonical baseline",
  };
  const entry2 = {
    forecasterId: "quantile-v2@2",
    modelName: "quantile-v2",
    modelVersion: "2",
    effectiveFromUtc: sat2Utc,
    effectiveFromPacific: "2026-11-07T00:00:00-08:00",
    recordedAtUtc: sat2Utc,
    artifactId: "art-20261107",
    reason: "Weekend promotion",
  };
  const makeWindow = (windowKey: "1h" | "24h" | "30d", windowSeconds: number, coveragePct: number) => ({
    windowKey,
    windowSeconds,
    startUtc: asOfUtc - windowSeconds,
    endUtc: asOfUtc,
    totalSlots: windowSeconds / 300,
    scoredSlots: windowSeconds / 300,
    evaluatedSlots: windowSeconds / 300,
    abstainedSlots: 0,
    missingActualSlots: 0,
    coveredSlots: Math.round((windowSeconds / 300) * (coveragePct / 100)),
    exceedanceCount: windowKey === "1h" ? 0 : windowKey === "24h" ? 1 : 12,
    coveragePct,
    abstentionRatePct: 0.0,
    meanPinballKw: windowKey === "1h" ? 0.015 : 0.42,
    normalizedPinballPct: windowKey === "1h" ? 0.002 : 0.05,
    meanExcessKw: 14.5,
    meanExcessPct: 1.72,
    maxShortfallKw: windowKey === "1h" ? 0.0 : 12.4,
    meanActualKw: 840.0,
  });
  const makeSeries = (seriesId: string, source: string, level: string, key: string | null, label: string, shortLabel: string, cov30d: number) => ({
    seriesId,
    source,
    level,
    key,
    label,
    shortLabel,
    latestActualUtc: asOfUtc,
    referenceMeanActualKw: 840.0,
    windows: {
      "1h": makeWindow("1h", 3600, 100.0),
      "24h": makeWindow("24h", 86400, 99.65),
      "30d": makeWindow("30d", 30 * 86400, cov30d),
    },
    detail24h: [
      { tsUtc: asOfUtc - 3600, actualKw: 810.0, forecastKw: 825.0, forecasterId: "quantile-v2@2", isExceedance: false },
      { tsUtc: asOfUtc - 1800, actualKw: 842.4, forecastKw: 830.0, forecasterId: "quantile-v2@2", isExceedance: true },
      { tsUtc: asOfUtc, actualKw: 820.0, forecastKw: 835.0, forecasterId: "quantile-v2@2", isExceedance: false },
    ],
    hourly30d: [
      {
        bucketStartUtc: asOfUtc - 10 * 86400,
        actualMinKw: 780.0, actualMeanKw: 805.0, actualMaxKw: 830.0,
        forecastAtMaxActualKw: 842.0, forecastMeanKw: 840.0,
        forecasterId: "persistence@1", exceedanceCount: 0, abstainedCount: 0, slotCount: 12,
      },
      {
        bucketStartUtc: asOfUtc - 3600,
        actualMinKw: 800.0, actualMeanKw: 825.0, actualMaxKw: 842.4,
        forecastAtMaxActualKw: 830.0, forecastMeanKw: 832.0,
        forecasterId: "quantile-v2@2", exceedanceCount: 1, abstainedCount: 0, slotCount: 12,
      },
    ],
    exceedances30d: [
      { tsUtc: asOfUtc - 1800, actualKw: 842.4, forecastKw: 830.0, shortfallKw: 12.4, forecasterId: "quantile-v2@2" },
    ],
    totalExceedances30d: 1,
    exceedancesTruncated: false,
  });

  return {
    schemaVersion: 1,
    timezone: "America/Los_Angeles",
    horizonSeconds: 3600,
    targetQuantile: 0.999,
    windowDays: 30,
    asOfUtc,
    objective: {
      name: "asymmetric_pinball_loss",
      quantile: 0.999,
      shortfallWeight: 0.999,
      excessWeight: 0.001,
      ratioLabel: "999:1",
      unit: "kW",
      lowerIsBetter: true,
    },
    activeForecaster: entry2,
    timeline: [entry1, entry2],
    series: [
      makeSeries("heatpump:fleet_total", "heatpump", "fleet_total", null, "Heatpump Fleet Total", "Heatpump Fleet", 99.92),
      makeSeries("nz_emi:total:NZ", "nz_emi", "total", "NZ", "NZ National Grid Total", "NZ Grid Total", 99.45),
    ],
    ...overrides,
  };
}

describe("parseActiveModelPayload", () => {
  it("accepts a valid multi-series active_model payload and pending null activeForecaster", () => {
    const parsed = parseActiveModelPayload(makeSampleActiveModelPayload());
    expect(parsed.activeForecaster?.forecasterId).toBe("quantile-v2@2");
    expect(parsed.timeline).toHaveLength(2);
    expect(parsed.series).toHaveLength(2);
    expect(parsed.series[0].windows["30d"].coveragePct).toBe(99.92);

    const pending = parseActiveModelPayload(
      makeSampleActiveModelPayload({ activeForecaster: null, timeline: [] }),
    );
    expect(pending.activeForecaster).toBeNull();
    expect(pending.timeline).toEqual([]);
  });

  it("rejects invalid quantiles, missing windows, out-of-range coverage, and bad truncation counts", () => {
    expect(() => parseActiveModelPayload(null)).toThrow(SchemaValidationError);
    expect(() => parseActiveModelPayload(makeSampleActiveModelPayload({ targetQuantile: 1.0 }))).toThrow(SchemaValidationError);
    expect(() => parseActiveModelPayload(makeSampleActiveModelPayload({ horizonSeconds: 0 }))).toThrow(SchemaValidationError);

    const badWindows = makeSampleActiveModelPayload();
    const s0 = (badWindows.series as Record<string, unknown>[])[0];
    delete (s0.windows as Record<string, unknown>)["1h"];
    expect(() => parseActiveModelPayload(badWindows)).toThrow(SchemaValidationError);

    const badCov = makeSampleActiveModelPayload();
    (((badCov.series as Record<string, unknown>[])[0].windows as Record<string, Record<string, unknown>>)["30d"]).coveragePct = 105;
    expect(() => parseActiveModelPayload(badCov)).toThrow(SchemaValidationError);

    const badTotal = makeSampleActiveModelPayload();
    (badTotal.series as Record<string, unknown>[])[0].totalExceedances30d = 0;
    expect(() => parseActiveModelPayload(badTotal)).toThrow(SchemaValidationError);
  });

  it("parses optional multi-horizon blendedWindows, forwardOutlook, exact hourly sums, and horizons index", () => {
    const raw = makeSampleActiveModelPayload({
      horizonSlug: "1w",
      blendedWindows: {
        "1h": { windowKey: "1h", seriesCount: 2, coveragePct: 100, normalizedPinballPct: 0.01, meanPinballKw: 0.1, abstentionRatePct: 0, exceedanceCount: 0, evaluatedSlots: 24, scoredSlots: 24, maxShortfallKw: 0 },
        "24h": { windowKey: "24h", seriesCount: 2, coveragePct: 99.8, normalizedPinballPct: 0.04, meanPinballKw: 0.3, abstentionRatePct: 0, exceedanceCount: 1, evaluatedSlots: 576, scoredSlots: 576, maxShortfallKw: 12.4 },
        "30d": { windowKey: "30d", seriesCount: 2, coveragePct: 99.7, normalizedPinballPct: 0.05, meanPinballKw: 0.4, abstentionRatePct: 0, exceedanceCount: 12, evaluatedSlots: 17280, scoredSlots: 17280, maxShortfallKw: 12.4 },
      },
      horizons: [
        { slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "active_model_1h", dataPath: "data/sections/active_model_1h.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z", summary: "ok", activeForecasterId: "quantile-v2@2", coverage30dPct: 99.7, normalizedPinball30dPct: 0.05, exceedances30d: 12 },
      ],
    });
    const s0 = (raw.series as Record<string, unknown>[])[0];
    ((s0.hourly30d as Record<string, unknown>[])[1]).evaluatedSlots = 12;
    ((s0.hourly30d as Record<string, unknown>[])[1]).shortfallSumKw = 12.4;
    ((s0.hourly30d as Record<string, unknown>[])[1]).excessSumKw = 84.0;
    ((s0.hourly30d as Record<string, unknown>[])[1]).maxShortfallKw = null;
    s0.forwardOutlook = {
      startUtc: 1794672300, endUtc: 1794675600, resolutionSeconds: 300, slotCount: 1,
      latestOriginUtc: 1794672000, maxForecastKw: 860, maxForecastUtc: 1794672300, meanForecastKw: 860,
      points: [{ tsUtc: 1794672300, forecastKw: 860, forecasterId: "quantile-v2@2", originUtc: 1794672000 }],
      buckets: [],
    };
    const parsed = parseActiveModelPayload(raw);
    expect(parsed.horizonSlug).toBe("1w");
    expect(parsed.blendedWindows?.["30d"].coveragePct).toBe(99.7);
    expect(parsed.horizons?.[0].sectionId).toBe("active_model_1h");
    expect(parsed.series[0].hourly30d[1].shortfallSumKw).toBe(12.4);
    expect(parsed.series[0].hourly30d[1].maxShortfallKw).toBeNull();
    expect(parsed.series[0].forwardOutlook?.points).toHaveLength(1);
    expect(parsed.headroom30d).toBeUndefined();
    expect(parsed.series[0].referenceMeanAbsActualKw).toBeUndefined();
  });

  it("parses optional referenceMeanAbsActualKw, headroom30d, evaluatedSlots30d, scoredSlots30d, and headroomSpark30d", () => {
    const raw = makeSampleActiveModelPayload({
      headroom30d: [
        { bucketStartUtc: 1763700000, minMarginPct: -12.4, medianMarginPct: -5.1, maxMarginPct: 1.35, exceedanceCount: 2, seriesCount: 9 },
      ],
      horizons: [
        {
          slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "active_model_1h",
          dataPath: "data/sections/active_model_1h.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z",
          summary: "ok", activeForecasterId: "quantile-v2@2", coverage30dPct: 99.7,
          normalizedPinball30dPct: 0.05, exceedances30d: 12,
          evaluatedSlots30d: 8640, scoredSlots30d: 8600, headroomSpark30d: [-4.2, -2.1, 1.35],
        },
      ],
    });
    ((raw.series as Record<string, unknown>[])[0]).referenceMeanAbsActualKw = 842.5;
    const parsed = parseActiveModelPayload(raw);
    expect(parsed.series[0].referenceMeanAbsActualKw).toBe(842.5);
    expect(parsed.headroom30d).toHaveLength(1);
    expect(parsed.headroom30d?.[0].maxMarginPct).toBe(1.35);
    expect(parsed.horizons?.[0].evaluatedSlots30d).toBe(8640);
    expect(parsed.horizons?.[0].scoredSlots30d).toBe(8600);
    expect(parsed.horizons?.[0].headroomSpark30d).toEqual([-4.2, -2.1, 1.35]);

    const badSpark = makeSampleActiveModelPayload({
      horizons: [
        {
          slug: "1h", horizonSeconds: 3600, label: "1 Hour", sectionId: "active_model_1h",
          dataPath: "data/sections/active_model_1h.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z",
          summary: "ok", activeForecasterId: null, coverage30dPct: null,
          normalizedPinball30dPct: null, exceedances30d: null,
          headroomSpark30d: [Number.NaN],
        },
      ],
    });
    expect(() => parseActiveModelPayload(badSpark)).toThrow(SchemaValidationError);
  });
});
