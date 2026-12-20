import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { buildOverlayChartModel, buildSvgPath } from "./granularityChartModel";
import { GranularityOverlayChart } from "./GranularityOverlayChart";

const GRID = { startUtc: 1700000000, stepSeconds: 3600, count: 200 };

describe("granularityChartModel and GranularityOverlayChart", () => {
  it("slices 7d window, scales by p50, and flags non-positive p50", () => {
    const vals = Array.from({ length: 200 }, (_, i) => 100 + (i % 24) * 10);
    const ref = { label: "UK Fleet", timezone: "Europe/London", p50Kw: 200, values: vals };
    const tgt = { label: "NZ GXP", timezone: "Pacific/Auckland", p50Kw: -5, values: vals.map((v) => -v) };
    const m = buildOverlayChartModel(GRID, "7d", ref, tgt, "p50", "utc");
    expect(m.refPoints).toHaveLength(168);
    expect(m.refPoints[0]?.y).toBeCloseTo((100 + (32 % 24) * 10) / 200, 6);
    expect(m.tgtPoints.every((p) => p.y === null)).toBe(true);
    expect(m.notes[0]).toContain("p50");
  });

  it("supports zscore, raw dual-axis, local wall-clock alignment, and path breaks", () => {
    const ref = { label: "UK", timezone: "Europe/London", p50Kw: 10, values: [10, 20, null, 30] };
    const tgt = { label: "NZ", timezone: "Pacific/Auckland", p50Kw: 1000, values: [1000, 2000, 3000, 4000] };
    const g = { startUtc: 1735689600, stepSeconds: 3600, count: 4 };
    const z = buildOverlayChartModel(g, "30d", ref, tgt, "zscore", "utc");
    expect(z.refPoints[0]?.y).toBeLessThan(0);
    expect(z.refPoints[2]?.y).toBeNull();
    const raw = buildOverlayChartModel(g, "30d", ref, tgt, "raw", "local");
    expect(raw.y2Max).toBeGreaterThan(raw.yMax * 10);
    expect(raw.tgtPoints[0]?.xEpoch).toBeGreaterThan(raw.refPoints[0]!.xEpoch);
    const d = buildSvgPath(z.refPoints, (x) => x - g.startUtc, (y) => y);
    expect(d.split("M").length - 1).toBe(2);
  });

  it("renders SVG markup with both series, dual axis in raw mode, and local alignment note", () => {
    const g = { startUtc: 1735689600, stepSeconds: 3600, count: 4 };
    const ref = { label: "UK Heat Pumps", timezone: "Europe/London", p50Kw: 50, values: [40, 50, 60, 55] };
    const tgt = { label: "NZ OTA2201", timezone: "Pacific/Auckland", p50Kw: 5000, values: [4500, 5000, 6200, 5100] };
    const html = renderToStaticMarkup(
      <GranularityOverlayChart grid={g} windowKey="30d" refSeries={ref} tgtSeries={tgt} scale="raw" align="local" />,
    );
    expect(html).toContain('data-series="ref"');
    expect(html).toContain('data-series="tgt"');
    expect(html).toContain("Target kW");
    expect(html).toContain("Local Time of Day");
  });
});
