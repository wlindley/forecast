import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleModelsPayload } from "../testing/fixtures";
import {
  buildOverlayTraceChartModel,
  computeNiceTicks,
  formatTraceXTick,
} from "./modelsTraceModel";
import { ModelsTracePanel } from "./ModelsTracePanel";

describe("modelsTraceModel axis polish", () => {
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

  it("renders 100% peak reference line and color-tinted legend chips in overlay mode", () => {
    const traceA = makeSampleModelsPayload().traces[0];
    const traceB = { ...traceA, seriesId: "nz_emi:total:NZ" };
    const model = buildOverlayTraceChartModel(
      [traceA, traceB],
      "detail",
      new Map([["heatpump:fleet_total", "var(--series-0)"], ["nz_emi:total:NZ", "var(--series-1)"]]),
      "UTC",
    );
    expect(model.peakRefY).not.toBeNull();
    expect(model.yTicks[0].label).toBe("0%");

    const html = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[traceA, traceB]}
        selectedSeriesId={null}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="UTC"
      />,
    );
    expect(html).toContain('data-peak-ref="1"');
    expect(html).toContain("var(--series-0-bg, var(--panel-alt))");
    expect(html).not.toContain("pill pill--err");
    expect(html).not.toContain('data-exceedance-marker="1"');
    expect(html).toContain('data-exceedance-strip="1"');
    expect(html).toContain('data-exceedance-strip-series="heatpump:fleet_total"');
    expect(html).toContain('data-exceedance-strip-series="nz_emi:total:NZ"');
    expect(html).toContain('data-pinball-chart="1"');
    expect(html).toContain('data-pinball-mode="step"');
    expect(html).toContain("Combined wQL (τ=0.999):");
    expect(html.match(/class="[^"]*\bsvg-scroll-wrap\b/g)).toHaveLength(1);
    expect(html.match(/data-aligned-scroll="1"/g)).toHaveLength(1);
    expect(html.match(/<svg\b/g)).toHaveLength(3);
    expect(html.match(/class="[^"]*\baligned-charts-sticky\b/g)).toHaveLength(3);
  });

  it("renders untruncated exceedance strip and pinball loss chart in single-series view", () => {
    const trace = makeSampleModelsPayload().traces[0];
    const html = renderToStaticMarkup(
      <ModelsTracePanel
        traces={[trace]}
        selectedSeriesId={trace.seriesId}
        onSelectSeries={() => {}}
        viewMode="detail"
        onViewModeChange={() => {}}
        timeZone="UTC"
      />,
    );
    expect(html).toContain('data-exceedance-strip="1"');
    expect(html).toContain('data-pinball-chart="1"');
    expect(html).toContain('data-pinball-mode="step"');
    expect(html.indexOf(">Per-5m</button>")).toBeGreaterThan(-1);
    expect(html.indexOf(">Per-5m</button>")).toBeLessThan(html.indexOf(">Cumulative</button>"));
    expect(html).toContain('data-pinball-baseline="1"');
    expect(html).toContain("Shortfall Cost");
    expect(html.match(/class="[^"]*\bsvg-scroll-wrap\b/g)).toHaveLength(1);
    expect(html.match(/data-aligned-scroll="1"/g)).toHaveLength(1);
    expect(html.match(/<svg\b/g)).toHaveLength(3);
    expect(html.match(/class="[^"]*\baligned-charts-sticky\b/g)).toHaveLength(3);
  });
});
