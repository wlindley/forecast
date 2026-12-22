import { describe, expect, it } from "vitest";
import type { ActiveModelHourlyBucket, ActiveModelPayload, ActiveModelSeriesPayload } from "../../data/types";
import { resolveMultiSeriesSelection } from "./forecastState";
import { isSeriesScored } from "./headroomModel";
import { buildBlendedWqlBuckets } from "./wqlModel";

const BASE_UTC = Date.UTC(2026, 11, 20, 12, 0, 0) / 1000;

function makeWin(windowKey: "1h" | "24h" | "30d", scoredSlots: number) {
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
    coveredSlots: scoredSlots,
    exceedanceCount: 0,
    coveragePct: scoredSlots > 0 ? 99.95 : null,
    abstentionRatePct: 0,
    meanPinballKw: scoredSlots > 0 ? 0.4 : null,
    normalizedPinballPct: scoredSlots > 0 ? 0.04 : null,
    meanExcessKw: 10,
    meanExcessPct: 1,
    maxShortfallKw: 0,
    meanActualKw: 1000,
  };
}

function makeHourly(overrides: Partial<ActiveModelHourlyBucket>): ActiveModelHourlyBucket {
  return {
    bucketStartUtc: BASE_UTC - 43200,
    actualMinKw: 800,
    actualMeanKw: 900,
    actualMaxKw: 950,
    forecastAtMaxActualKw: 1000,
    forecastMeanKw: 990,
    forecasterId: "lgbm_v2",
    exceedanceCount: 0,
    abstainedCount: 0,
    slotCount: 12,
    ...overrides,
  };
}

function makeSeries(
  seriesId: string,
  shortLabel: string,
  overrides: Partial<ActiveModelSeriesPayload> = {},
): ActiveModelSeriesPayload {
  return {
    seriesId,
    source: seriesId.split(":")[0],
    level: "total",
    key: null,
    label: `${shortLabel} Load`,
    shortLabel,
    latestActualUtc: BASE_UTC,
    referenceMeanActualKw: 1000,
    referenceMeanAbsActualKw: 1000,
    bucketSeconds: 3600,
    windows: { "1h": makeWin("1h", 12), "24h": makeWin("24h", 288), "30d": makeWin("30d", 8640) },
    detail24h: [],
    hourly30d: [],
    exceedances30d: [],
    totalExceedances30d: 0,
    exceedancesTruncated: false,
    ...overrides,
  };
}

function makePayload(series: readonly ActiveModelSeriesPayload[], asOfUtc = BASE_UTC): ActiveModelPayload {
  return {
    schemaVersion: 1,
    timezone: "UTC",
    horizonSeconds: 3600,
    horizonSlug: "1h",
    targetQuantile: 0.999,
    windowDays: 30,
    asOfUtc,
    objective: {
      name: "pinball_q999",
      quantile: 0.999,
      shortfallWeight: 0.999,
      excessWeight: 0.001,
      ratioLabel: "999:1",
      unit: "kW",
      lowerIsBetter: true,
    },
    activeForecaster: null,
    timeline: [],
    series,
  };
}

describe("wqlModel blended GeoMean wQL and simultaneous breach counts", () => {
  it("computes 12h GeoMean wQL % and simultaneous breach counts from pinballSumKw", () => {
    const b0 = Math.floor((BASE_UTC - 43200) / 43200) * 43200;
    const s1 = makeSeries("s:hp", "HP", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, pinballSumKw: 4.8, evaluatedSlots: 12, exceedanceCount: 1 }),
        makeHourly({ bucketStartUtc: b0 + 3600, pinballSumKw: 4.8, evaluatedSlots: 12, exceedanceCount: 0 }),
      ],
    });
    const s2 = makeSeries("s:nz", "NZ", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, pinballSumKw: 10.8, evaluatedSlots: 12, exceedanceCount: 3 }),
      ],
    });
    const s3 = makeSeries("s:wlg", "WLG", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, pinballSumKw: 4.8, evaluatedSlots: 12, exceedanceCount: 0 }),
      ],
    });

    const buckets = buildBlendedWqlBuckets(makePayload([s1, s2, s3]), [s1, s2, s3], "30d");
    expect(buckets).toHaveLength(1);
    expect(buckets[0].tsUtc).toBe(b0);
    expect(buckets[0].seriesCount).toBe(3);
    expect(buckets[0].breachingCount).toBe(2);
    expect(buckets[0].totalExceedances).toBe(4);
    expect(buckets[0].breachingLabels).toEqual(["NZ", "HP"]);
    const expectedGeo = Math.exp((Math.log(0.04) + Math.log(0.09) + Math.log(0.04)) / 3);
    expect(buckets[0].geoMeanWqlPct).toBeCloseTo(expectedGeo, 6);
  });

  it("supports shortfallSumKw/excessSumKw fallback, actualMaxKw fallback, and abstention skipping", () => {
    const b0 = Math.floor((BASE_UTC - 43200) / 43200) * 43200;
    const sShortfall = makeSeries("s:sf", "SF", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, shortfallSumKw: 10, excessSumKw: 100, slotCount: 12, abstainedCount: 2, exceedanceCount: 1 }),
      ],
    });
    const sFallback = makeSeries("s:fb", "FB", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, actualMaxKw: 1010, forecastAtMaxActualKw: 1000, slotCount: 12, abstainedCount: 0, exceedanceCount: 1 }),
      ],
    });
    const sAbstained = makeSeries("s:ab", "AB", {
      referenceMeanAbsActualKw: 1000,
      hourly30d: [
        makeHourly({ bucketStartUtc: b0, evaluatedSlots: 0, pinballSumKw: 0, exceedanceCount: 0 }),
      ],
    });
    const buckets = buildBlendedWqlBuckets(makePayload([sShortfall, sFallback, sAbstained]), [sShortfall, sFallback, sAbstained], "30d");
    expect(buckets).toHaveLength(1);
    expect(buckets[0].seriesCount).toBe(2);
    const wqlSf = ((10 * 0.999 + 100 * 0.001) / 10 / 1000) * 100;
    const wqlFb = ((0.999 * 10) / 1000) * 100;
    expect(buckets[0].geoMeanWqlPct).toBeCloseTo(Math.sqrt(wqlSf * wqlFb), 6);
  });

  it("handles zero-pinball series cleanly and skips zero-scale series", () => {
    const b0 = Math.floor((BASE_UTC - 43200) / 43200) * 43200;
    const z1 = makeSeries("s:z1", "Z1", {
      hourly30d: [makeHourly({ bucketStartUtc: b0, pinballSumKw: 0, evaluatedSlots: 12 })],
    });
    const z2 = makeSeries("s:z2", "Z2", {
      hourly30d: [makeHourly({ bucketStartUtc: b0, pinballSumKw: 0, evaluatedSlots: 12 })],
    });
    const zeroBuckets = buildBlendedWqlBuckets(makePayload([z1, z2]), [z1, z2], "30d");
    expect(zeroBuckets[0].geoMeanWqlPct).toBe(0);

    const pos = makeSeries("s:pos", "POS", {
      hourly30d: [makeHourly({ bucketStartUtc: b0, pinballSumKw: 4.8, evaluatedSlots: 12 })],
    });
    const badScale = makeSeries("s:bad", "BAD", {
      referenceMeanActualKw: 0,
      referenceMeanAbsActualKw: 0,
      hourly30d: [makeHourly({ bucketStartUtc: b0, actualMeanKw: 0, actualMaxKw: 0, pinballSumKw: 4.8, evaluatedSlots: 12 })],
    });
    const mixed = buildBlendedWqlBuckets(makePayload([z1, pos, badScale]), [z1, pos, badScale], "30d");
    expect(mixed[0].seriesCount).toBe(2);
    expect(Number.isFinite(mixed[0].geoMeanWqlPct)).toBe(true);
    expect(mixed[0].geoMeanWqlPct).toBeCloseTo(Math.sqrt(1e-5 * 0.04), 6);
  });

  it("groups 24h detail24h into 30m buckets capped to 48 and caps 30d to 60 buckets", () => {
    const detailPts = Array.from({ length: 55 }, (_, i) => ({
      tsUtc: BASE_UTC - (54 - i) * 1800,
      actualKw: i === 54 ? 1050 : 950,
      forecastKw: 1000,
      forecasterId: "lgbm_v2",
      isExceedance: i === 54,
    }));
    const hourlyPts = Array.from({ length: 65 }, (_, i) =>
      makeHourly({ bucketStartUtc: BASE_UTC - (64 - i) * 43200, pinballSumKw: 4.8, evaluatedSlots: 12 }),
    );
    const s = makeSeries("s:hp", "HP", { detail24h: detailPts, hourly30d: hourlyPts });
    const buckets24h = buildBlendedWqlBuckets(makePayload([s]), [s], "24h");
    expect(buckets24h.length).toBeLessThanOrEqual(48);
    expect(buckets24h[buckets24h.length - 1].breachingCount).toBe(1);
    expect(buckets24h[buckets24h.length - 1].breachingLabels).toEqual(["HP"]);

    const buckets30d = buildBlendedWqlBuckets(makePayload([s]), [s], "30d");
    expect(buckets30d).toHaveLength(60);
  });

  it("classifies scored vs warming series and lifts the 5-series cap in Multi-Series selection", () => {
    const scored9 = Array.from({ length: 9 }, (_, i) => makeSeries(`s:${i}`, `S${i}`));
    const warming7 = [
      makeSeries("hp", "HP"),
      makeSeries("nz", "NZ"),
      ...Array.from({ length: 7 }, (_, i) => makeSeries(`warm:${i}`, `W${i}`, {
        windows: { "1h": makeWin("1h", 0), "24h": makeWin("24h", 0), "30d": makeWin("30d", 0) },
      })),
    ];

    expect(isSeriesScored(warming7[0], "30d")).toBe(true);
    expect(isSeriesScored(warming7[2], "30d")).toBe(false);

    expect(resolveMultiSeriesSelection(undefined, scored9, "30d")).toEqual(["s:0", "s:1", "s:2", "s:3", "s:4"]);
    expect(resolveMultiSeriesSelection(scored9.map((s) => s.seriesId).join(","), scored9, "30d")).toHaveLength(9);
    expect(resolveMultiSeriesSelection(undefined, warming7, "30d")).toEqual(["hp", "nz"]);
  });
});
