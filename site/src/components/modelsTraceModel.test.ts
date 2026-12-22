import { describe, expect, it } from "vitest";
import { makeSampleModelsPayload } from "../testing/fixtures";
import {
  buildOverlayTraceChartModel,
  computeNiceTicks,
  computePeakAbsActual,
  formatTraceXTick,
} from "./modelsTraceModel";

describe("modelsTraceModel", () => {
  it("snaps non-negative Y-axis bounds to clean round steps anchored at 0", () => {
    expect(computeNiceTicks(14, 209)).toEqual([0, 50, 100, 150, 200, 250]);
    expect(computeNiceTicks(42, 112)).toEqual([0, 25, 50, 75, 100, 125]);
    expect(computeNiceTicks(-25, 75)).toEqual([-40, -20, 0, 20, 40, 60, 80]);
  });

  it("includes time-of-day on 24h-72h spans to prevent duplicate date labels", () => {
    const ts = 1796990400;
    expect(formatTraceXTick(ts, 43200, "UTC")).toMatch(/^\d{2}:\d{2}$/);
    expect(formatTraceXTick(ts, 86400 * 2, "UTC")).toMatch(/^[A-Z][a-z]{2} \d{1,2} \d{2}:\d{2}$/);
    expect(formatTraceXTick(ts, 86400 * 7, "UTC")).toMatch(/^[A-Z][a-z]{2} \d{1,2}$/);
  });

  it("normalizes each series independently by its max absolute actual load", () => {
    const traceA = makeSampleModelsPayload().traces[0];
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
    expect(model.peakRefY).not.toBeNull();
    expect(model.yTicks[0].label).toBe("0%");
    expect(model.yTicks[model.yTicks.length - 1].label).toContain("%");
  });
});
