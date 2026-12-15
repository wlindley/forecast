import { describe, expect, it } from "vitest";
import {
  buildDetailExceedanceStrip,
  buildDetailPinballModel,
  buildHourlyExceedanceStrip,
  buildHourlyPinballModel,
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
});
