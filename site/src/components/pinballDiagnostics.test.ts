import { describe, expect, it } from "vitest";
import {
  buildCombinedWqlModel,
  buildDetailExceedanceStrip,
  buildDetailPinballModel,
  buildHourlyExceedanceStrip,
  buildHourlyPinballModel,
  buildOverlayExceedanceStrips,
  computeSlotPinball,
  formatPinballTick,
} from "./pinballDiagnostics";

describe("pinballDiagnostics", () => {
  it("computes asymmetric tau=0.999 pinball shortfall and excess costs", () => {
    const sf = computeSlotPinball(200, 100, 0.999);
    expect(sf.shortfallCost).toBeCloseTo(99.9, 6);
    expect(sf.excessCost).toBeCloseTo(0, 6);
    expect(sf.total).toBeCloseTo(99.9, 6);

    const ex = computeSlotPinball(100, 1100, 0.999);
    expect(ex.shortfallCost).toBeCloseTo(0, 6);
    expect(ex.excessCost).toBeCloseTo(1.0, 6);
    expect(ex.total).toBeCloseTo(1.0, 6);
  });

  it("builds an untruncated hourly exceedance strip from bucket counts", () => {
    const startUtc = 1797100800;
    const buckets = [
      { bucketStartUtc: startUtc, actualMeanKw: 500, actualMaxKw: 520, forecastAtMaxActualKw: 600, forecastMeanKw: 600, exceedanceCount: 0, slotCount: 12 },
      { bucketStartUtc: startUtc + 3600, actualMeanKw: 500, actualMaxKw: 650, forecastAtMaxActualKw: 550, forecastMeanKw: 540, exceedanceCount: 3, slotCount: 12 },
      { bucketStartUtc: startUtc + 7200, actualMeanKw: 500, actualMaxKw: 700, forecastAtMaxActualKw: 500, forecastMeanKw: 500, exceedanceCount: 12, slotCount: 12 },
    ];
    const strip = buildHourlyExceedanceStrip(buckets, startUtc, startUtc + 10800, "UTC");
    expect(strip.totalExceedances).toBe(15);
    expect(strip.affectedBuckets).toBe(2);
    expect(strip.totalBuckets).toBe(3);
    expect(strip.cells).toHaveLength(2);
    expect(strip.cells[0].opacity).toBeLessThan(strip.cells[1].opacity);
    expect(strip.cells[1].opacity).toBeCloseTo(1, 2);
  });

  it("builds a detail exceedance strip for 5-minute points", () => {
    const startUtc = 1797100800;
    const pts = [
      { tsUtc: startUtc + 300, actualKw: 500, forecastKw: 600, isExceedance: false },
      { tsUtc: startUtc + 600, actualKw: 650, forecastKw: 600, isExceedance: true },
    ];
    const strip = buildDetailExceedanceStrip(pts, startUtc, startUtc + 3600, "UTC");
    expect(strip.totalExceedances).toBe(1);
    expect(strip.affectedBuckets).toBe(1);
    expect(strip.isHourly).toBe(false);
  });

  it("builds cumulative and step pinball models on 5m detail with baseline comparison", () => {
    const startUtc = 1797100800;
    const pts = [
      { tsUtc: startUtc + 300, actualKw: 500, forecastKw: 1500, baselineKw: 400, isExceedance: false },
      { tsUtc: startUtc + 600, actualKw: 600, forecastKw: 1600, baselineKw: 500, isExceedance: false },
    ];
    const cum = buildDetailPinballModel(pts, 0.999, startUtc, startUtc + 3600, "cumulative", [], "UTC");
    expect(cum.hasData).toBe(true);
    expect(cum.unitLabel).toBe("kWh");
    expect(cum.excessAreaPath).not.toBe("");
    expect(cum.baselinePath).not.toBe("");
    expect(cum.summary.meanExcessPinballKw).toBeCloseTo(1.0, 4);
    expect(cum.summary.meanShortfallPinballKw).toBeCloseTo(0, 4);
    expect(cum.summary.baselineMeanPinballKw).toBeCloseTo(99.9, 4);
    expect(cum.summary.isEstimated).toBe(false);

    const step = buildDetailPinballModel(pts, 0.999, startUtc, startUtc + 3600, "step", [], "UTC");
    expect(step.hasData).toBe(true);
    expect(step.unitLabel).toBe("kW");
    expect(step.bars).toHaveLength(2);
    expect(step.baselinePath).not.toBe("");
  });

  it("builds hourly pinball model combining shortfall exceedances and excess headroom", () => {
    const startUtc = 1797100800;
    const buckets = [
      { bucketStartUtc: startUtc, actualMeanKw: 500, actualMaxKw: 550, forecastAtMaxActualKw: 1500, forecastMeanKw: 1500, exceedanceCount: 0, slotCount: 12 },
      { bucketStartUtc: startUtc + 3600, actualMeanKw: 500, actualMaxKw: 700, forecastAtMaxActualKw: 600, forecastMeanKw: 600, exceedanceCount: 2, slotCount: 12 },
    ];
    const excs = [
      { tsUtc: startUtc + 3900, shortfallKw: 100 },
      { tsUtc: startUtc + 4200, shortfallKw: 80 },
    ];
    const model = buildHourlyPinballModel(buckets, excs, 0.999, startUtc, startUtc + 7200, "cumulative", [], "UTC");
    expect(model.hasData).toBe(true);
    expect(model.summary.isEstimated).toBe(true);
    expect(model.summary.meanShortfallPinballKw!).toBeGreaterThan(model.summary.meanExcessPinballKw!);
    expect(model.summary.shortfallSharePct!).toBeGreaterThan(85);
  });

  it("formats pinball and sub-0.1 wQL axis ticks cleanly without collapsing small steps", () => {
    expect(formatPinballTick(0)).toBe("0");
    expect(formatPinballTick(0.0025)).toBe("0.0025");
    expect(formatPinballTick(0.025)).toBe("0.025");
    expect(formatPinballTick(0.05)).toBe("0.05");
    expect(formatPinballTick(0.5)).toBe("0.50");
    expect(formatPinballTick(12.5)).toBe("12.5");
    expect(formatPinballTick(250)).toBe("250");
    expect(formatPinballTick(2500)).toBe("2.5k");
  });

  it("builds stacked per-series exceedance strips with untruncated counts and labeled tooltips", () => {
    const startUtc = 1797100800;
    const rows = buildOverlayExceedanceStrips(
      [
        {
          seriesId: "heatpump:fleet_total", shortLabel: "HP", color: "var(--series-0)",
          detailPoints: [
            { tsUtc: startUtc + 300, actualKw: 100, forecastKw: 120, isExceedance: false },
            { tsUtc: startUtc + 600, actualKw: 130, forecastKw: 120, isExceedance: true },
          ],
          hourlyBuckets: [
            { bucketStartUtc: startUtc, actualMeanKw: 100, actualMaxKw: 130, forecastAtMaxActualKw: 120, forecastMeanKw: 120, exceedanceCount: 2, slotCount: 12 },
          ],
        },
        {
          seriesId: "nz_emi:total:NZ", shortLabel: "NZ", color: "var(--series-1)",
          detailPoints: [
            { tsUtc: startUtc + 300, actualKw: 500000, forecastKw: 600000, isExceedance: false },
            { tsUtc: startUtc + 600, actualKw: 500000, forecastKw: 600000, isExceedance: false },
          ],
          hourlyBuckets: [
            { bucketStartUtc: startUtc, actualMeanKw: 500000, actualMaxKw: 520000, forecastAtMaxActualKw: 500000, forecastMeanKw: 510000, exceedanceCount: 5, slotCount: 12 },
          ],
        },
      ],
      "detail", startUtc, startUtc + 3600, "UTC",
    );
    expect(rows.map((r) => [r.shortLabel, r.strip.totalExceedances])).toEqual([["HP", 1], ["NZ", 0]]);
    expect(rows[0].strip.cells[0].tooltip).toMatch(/^HP · /);

    const hourlyRows = buildOverlayExceedanceStrips(
      [
        {
          seriesId: "heatpump:fleet_total", shortLabel: "HP", color: "var(--series-0)",
          hourlyBuckets: [
            { bucketStartUtc: startUtc, actualMeanKw: 100, actualMaxKw: 130, forecastAtMaxActualKw: 120, forecastMeanKw: 120, exceedanceCount: 2, slotCount: 12 },
          ],
        },
        {
          seriesId: "nz_emi:total:NZ", shortLabel: "NZ", color: "var(--series-1)",
          hourlyBuckets: [
            { bucketStartUtc: startUtc, actualMeanKw: 500000, actualMaxKw: 520000, forecastAtMaxActualKw: 500000, forecastMeanKw: 510000, exceedanceCount: 5, slotCount: 12 },
          ],
        },
      ],
      "hourly", startUtc, startUtc + 3600, "UTC",
    );
    expect(hourlyRows.map((r) => r.strip.totalExceedances)).toEqual([2, 5]);
    expect(hourlyRows[1].strip.cells[0].tooltip).toMatch(/^NZ · /);
    expect(hourlyRows[0].strip.cells[0].key).not.toBe(hourlyRows[1].strip.cells[0].key);
  });

  it("computes equal-weighted Combined wQL (%) invariant to series load scale in detail and hourly modes", () => {
    const startUtc = 1797100800;
    const smallDetail = [
      { tsUtc: startUtc + 300, actualKw: 100, forecastKw: 200, baselineKw: 90, isExceedance: false },
      { tsUtc: startUtc + 600, actualKw: 100, forecastKw: 90, baselineKw: 100, isExceedance: true },
    ];
    const largePerfectDetail = [
      { tsUtc: startUtc + 300, actualKw: 500000, forecastKw: 500000, baselineKw: 450000, isExceedance: false },
      { tsUtc: startUtc + 600, actualKw: 500000, forecastKw: 500000, baselineKw: 500000, isExceedance: false },
    ];
    const series = [
      { seriesId: "heatpump:fleet_total", shortLabel: "HP", color: "var(--series-0)", detailPoints: smallDetail },
      { seriesId: "nz_emi:total:NZ", shortLabel: "NZ", color: "var(--series-1)", detailPoints: largePerfectDetail },
    ];
    const step = buildCombinedWqlModel(series, "detail", 0.999, startUtc, startUtc + 3600, "step", "UTC");
    expect(step.hasData).toBe(true);
    expect(step.unitLabel).toBe("%");
    expect(step.bars).toHaveLength(2);
    expect(step.baselinePath).not.toBe("");
    expect(step.summary.seriesCount).toBe(2);
    expect(step.summary.isEstimated).toBe(false);
    expect(step.summary.meanShortfallWqlPct).toBeCloseTo(4.995 / 2, 5);
    expect(step.summary.meanExcessWqlPct).toBeCloseTo(0.05 / 2, 5);
    expect(step.summary.meanWqlPct).toBeCloseTo(5.045 / 2, 5);
    expect(step.summary.baselineMeanWqlPct).toBeCloseTo(4.995, 5);

    const cum = buildCombinedWqlModel(series, "detail", 0.999, startUtc, startUtc + 3600, "cumulative", "UTC");
    expect(cum.unitLabel).toBe("%");
    expect(cum.shortfallAreaPath).not.toBe("");
    expect(cum.totalLinePath).not.toBe("");
    expect(cum.baselinePath).not.toBe("");

    const hourlySeries = [
      {
        seriesId: "heatpump:fleet_total", shortLabel: "HP", color: "var(--series-0)",
        hourlyBuckets: [
          { bucketStartUtc: startUtc, actualMeanKw: 100, actualMaxKw: 120, forecastAtMaxActualKw: 100, forecastMeanKw: 110, exceedanceCount: 1, slotCount: 12 },
        ],
        exceedances: [{ tsUtc: startUtc + 300, shortfallKw: 20 }],
      },
      {
        seriesId: "nz_emi:total:NZ", shortLabel: "NZ", color: "var(--series-1)",
        hourlyBuckets: [
          { bucketStartUtc: startUtc, actualMeanKw: 500000, actualMaxKw: 600000, forecastAtMaxActualKw: 500000, forecastMeanKw: 550000, exceedanceCount: 1, slotCount: 12 },
        ],
        exceedances: [{ tsUtc: startUtc + 300, shortfallKw: 100000 }],
      },
    ];
    const singleSmall = buildCombinedWqlModel([hourlySeries[0]], "hourly", 0.999, startUtc, startUtc + 3600, "step", "UTC");
    const bothHourly = buildCombinedWqlModel(hourlySeries, "hourly", 0.999, startUtc, startUtc + 3600, "step", "UTC");
    expect(bothHourly.summary.isEstimated).toBe(true);
    expect(bothHourly.summary.seriesCount).toBe(2);
    expect(bothHourly.summary.meanWqlPct).toBeCloseTo(singleSmall.summary.meanWqlPct!, 6);
  });

  it("handles empty, non-positive-load, and partially overlapping series cleanly in Combined wQL", () => {
    const startUtc = 1797100800;
    const empty = buildCombinedWqlModel([], "detail", 0.999, startUtc, startUtc + 3600, "step", "UTC");
    expect(empty.hasData).toBe(false);
    expect(empty.summary.seriesCount).toBe(0);
    expect(empty.summary.meanWqlPct).toBeNull();

    const mixed = buildCombinedWqlModel(
      [
        {
          seriesId: "zero_load", shortLabel: "ZERO", color: "var(--series-0)",
          detailPoints: [{ tsUtc: startUtc + 300, actualKw: 0, forecastKw: 10, isExceedance: false }],
        },
        {
          seriesId: "all_null", shortLabel: "NULL", color: "var(--series-1)",
          detailPoints: [{ tsUtc: startUtc + 300, actualKw: null, forecastKw: 10, isExceedance: false }],
        },
        {
          seriesId: "a", shortLabel: "A", color: "var(--series-2)",
          detailPoints: [
            { tsUtc: startUtc + 300, actualKw: 100, forecastKw: 200, isExceedance: false },
            { tsUtc: startUtc + 600, actualKw: 100, forecastKw: 200, isExceedance: false },
          ],
        },
        {
          seriesId: "b", shortLabel: "B", color: "var(--series-3)",
          detailPoints: [{ tsUtc: startUtc + 600, actualKw: 100, forecastKw: 300, isExceedance: false }],
        },
      ],
      "detail", 0.999, startUtc, startUtc + 3600, "step", "UTC",
    );
    expect(mixed.hasData).toBe(true);
    expect(mixed.summary.seriesCount).toBe(2);
    expect(mixed.bars).toHaveLength(2);
    expect(mixed.summary.meanExcessWqlPct).toBeCloseTo((0.1 + 0.2) / 2, 5);
  });

  it("scores mixed-quantile detail points and hourly buckets using each record targetQuantile", () => {
    const startUtc = 1797100800;
    const pts = [
      { tsUtc: startUtc + 300, actualKw: 100, forecastKw: 200, isExceedance: false, targetQuantile: 0.999 },
      { tsUtc: startUtc + 600, actualKw: 100, forecastKw: 200, isExceedance: false, targetQuantile: 0.99 },
    ];
    const detail = buildDetailPinballModel(pts, 0.99, startUtc, startUtc + 3600, "step", [], "UTC");
    expect(detail.summary.meanExcessPinballKw).toBeCloseTo((0.1 + 1.0) / 2, 6);

    const buckets = [
      {
        bucketStartUtc: startUtc,
        actualMeanKw: 100, actualMaxKw: 100, forecastAtMaxActualKw: 200, forecastMeanKw: 200,
        exceedanceCount: 0, slotCount: 12, targetQuantile: 0.999,
      },
      {
        bucketStartUtc: startUtc + 3600,
        actualMeanKw: 100, actualMaxKw: 100, forecastAtMaxActualKw: 200, forecastMeanKw: 200,
        exceedanceCount: 0, slotCount: 12, targetQuantile: 0.99,
      },
    ];
    const hourly = buildHourlyPinballModel(buckets, [], 0.99, startUtc, startUtc + 7200, "step", [], "UTC");
    expect(hourly.summary.meanExcessPinballKw).toBeCloseTo((0.1 + 1.0) / 2, 6);
  });
});
