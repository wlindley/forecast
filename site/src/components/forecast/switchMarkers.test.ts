import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { buildSwitchMarkers, SwitchMarkerLines } from "./switchMarkers";

function makeEntry(forecasterId: string, effectiveFromUtc: number): ActiveForecasterTimelineEntry {
  return {
    forecasterId,
    modelName: forecasterId,
    modelVersion: "1.0.0",
    effectiveFromUtc,
    effectiveFromPacific: "2026-12-11T00:00:00-08:00",
    recordedAtUtc: effectiveFromUtc,
    artifactId: null,
    reason: "promotion",
  };
}

describe("buildSwitchMarkers", () => {
  it("returns empty when timeline has <= 1 entry or timestamps has < 2 points", () => {
    const timeline = [makeEntry("m0", 1000)];
    expect(buildSwitchMarkers(timeline, 3600, [1000, 5000], 50, 600, "UTC")).toEqual([]);
    expect(buildSwitchMarkers([makeEntry("m0", 1000), makeEntry("m1", 2000)], 3600, [5600], 50, 600, "UTC")).toEqual([]);
    expect(buildSwitchMarkers([], 3600, [1000, 5000], 50, 600, "UTC")).toEqual([]);
  });

  it("ignores the initial timeline entry and filters switches by effectiveFromUtc + horizonSeconds", () => {
    const timeline = [
      makeEntry("initial_model", 1000),
      makeEntry("before_window", 4000),
      makeEntry("in_window", 7000),
      makeEntry("at_end", 16400),
      makeEntry("after_window", 17000),
    ];
    const markers = buildSwitchMarkers(timeline, 3600, [10000, 15000, 20000], 50, 600, "UTC");
    expect(markers.map((m) => m.label)).toEqual(["in_window", "at_end"]);
    expect(markers[0].key).toBe("7000-in_window");
    expect(markers[0].x).toBeCloseTo(50 + ((0 + 600 / 5000) / 2) * 600, 6);
    expect(markers[1].x).toBeCloseTo(650, 6);
    expect(markers[0].tooltip).toContain("Switch to in_window at");
    expect(markers[0].tooltip).toContain("(effective ");
  });

  it("uses piecewise-linear interpolation across non-uniform timestamp spacing", () => {
    const timestamps = [0, 300, 600, 4200];
    const timeline = [
      makeEntry("base", 0),
      makeEntry("mid_5m", 150),
      makeEntry("mid_1h", 2100),
    ];
    const markers = buildSwitchMarkers(timeline, 300, timestamps, 100, 300, "UTC");
    expect(markers).toHaveLength(2);
    expect(markers[0].x).toBeCloseTo(100 + (1.5 / 3) * 300, 6);
    expect(markers[1].x).toBeCloseTo(100 + (2.5 / 3) * 300, 6);
  });

  it("emits a promoted-date marker on multi-day horizons (1w/1m) before target effect matures, plus switch marker when in range", () => {
    const day = 86_400;
    const timeline = [makeEntry("persistence@1", 0), makeEntry("mstl_remainder@1", 29 * day)];
    const historicalOnly = buildSwitchMarkers(timeline, 7 * day, [0, 15 * day, 30 * day], 50, 600, "UTC");
    expect(historicalOnly).toHaveLength(1);
    expect(historicalOnly[0].kind).toBe("promoted");
    expect(historicalOnly[0].label).toBe("Promoted: mstl_remainder@1");
    expect(historicalOnly[0].tooltip).toContain("promoted at");
    expect(historicalOnly[0].tooltip).toContain("scored targets switch at");

    const withOutlook = buildSwitchMarkers(timeline, 7 * day, [0, 30 * day, 37 * day], 50, 600, "UTC");
    expect(withOutlook.map((m) => m.kind)).toEqual(["promoted", "switch"]);
    expect(withOutlook[1].label).toBe("mstl_remainder@1");
  });
});

describe("SwitchMarkerLines", () => {
  it("renders dashed warn lines, right-edge anchor flip, staggered labels within 80px, and tooltips", () => {
    const markers = [
      { key: "1-alpha", x: 120, label: "alpha", tooltip: "Switch to alpha" },
      { key: "2-beta", x: 160, label: "beta", tooltip: "Switch to beta" },
      { key: "3-gamma", x: 680, label: "gamma", tooltip: "Switch to gamma" },
    ];
    const html = renderToStaticMarkup(
      createElement("svg", null, createElement(SwitchMarkerLines, { markers, topY: 18, bottomY: 202, rightX: 706, showLabels: true })),
    );
    expect(html).toContain('data-switch-marker="alpha"');
    expect(html).toContain('data-switch-marker="beta"');
    expect(html).toContain('data-switch-marker="gamma"');
    expect(html).toContain('stroke="var(--warn)"');
    expect(html).toContain('stroke-dasharray="4 3"');
    expect(html).toContain('y="29"');
    expect(html).toContain('y="41"');
    expect(html).toContain('x="676"');
    expect(html).toContain('text-anchor="end"');
    expect(html).toContain("<title>Switch to alpha</title>");
  });

  it("staggers long switch labels separated by >80px whose bounding boxes still overlap near the right edge", () => {
    const markers = [
      { key: "1-kalman", x: 540, label: "fixed_kalman_seasonal@1", tooltip: "Switch to kalman" },
      { key: "2-knn", x: 685, label: "knn_trajectory_analog@1", tooltip: "Switch to knn" },
    ];
    const html = renderToStaticMarkup(
      createElement("svg", null, createElement(SwitchMarkerLines, { markers, topY: 18, bottomY: 202, rightX: 706, showLabels: true })),
    );
    expect(html).toContain('y="29"');
    expect(html).toContain('y="41"');
    expect(html).toContain('text-anchor="end"');
  });

  it("omits text labels when showLabels is false and renders nothing for empty markers", () => {
    const markers = [{ key: "1-alpha", x: 200, label: "alpha", tooltip: "Switch to alpha" }];
    const noLabelsHtml = renderToStaticMarkup(
      createElement("svg", null, createElement(SwitchMarkerLines, { markers, topY: 10, bottomY: 94, rightX: 706, showLabels: false })),
    );
    expect(noLabelsHtml).toContain('data-switch-marker="alpha"');
    expect(noLabelsHtml).toContain("<line");
    expect(noLabelsHtml).not.toContain("<text");
    expect(noLabelsHtml).toContain("<title>Switch to alpha</title>");

    const emptyHtml = renderToStaticMarkup(
      createElement("svg", null, createElement(SwitchMarkerLines, { markers: [], topY: 10, bottomY: 94, rightX: 706, showLabels: true })),
    );
    expect(emptyHtml).toBe("<svg></svg>");
  });

  it("drops switch labels overlapping reservedTopIntervals (such as Now →) to the next lane", () => {
    const markers = [
      { key: "1-promoted", x: 370, label: "Promoted: fixed_kalman_seasonal@1", tooltip: "Promoted", kind: "promoted" as const },
      { key: "2-switch", x: 685, label: "mstl_remainder@1", tooltip: "Switch", kind: "switch" as const },
    ];
    const html = renderToStaticMarkup(
      createElement(
        "svg",
        null,
        createElement(SwitchMarkerLines, {
          markers, topY: 18, bottomY: 202, rightX: 706, showLabels: true, reservedTopIntervals: [[380, 426]],
        }),
      ),
    );
    expect(html).toContain('y="41"');
    expect(html).toContain('y="29"');
    const promotedChunk = html.slice(html.indexOf('data-switch-marker="Promoted: fixed_kalman_seasonal@1"'), html.indexOf('data-switch-marker="mstl_remainder@1"'));
    expect(promotedChunk).toContain('y="41"');
  });
});
