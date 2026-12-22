import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ActiveForecasterTimelineEntry, ActiveModelSeriesPayload, ActiveModelWindowSummary } from "../../data/types";
import { resolveActiveMode } from "./forecastState";
import { ForwardOutlookChart } from "./ForwardOutlookChart";
import { buildSingleSeriesModel } from "./headroomModel";
import { buildForwardOutlookModel, findNearestPoint, hasSeriesForwardOutlook } from "./outlookModel";
import { SingleSeriesChart } from "./SingleSeriesChart";

const DAY = 86_400;
const AS_OF = 1_797_946_500;

function emptyWindow(windowKey: "1h" | "24h" | "30d"): ActiveModelWindowSummary {
  const windowSeconds = windowKey === "1h" ? 3600 : windowKey === "24h" ? DAY : 30 * DAY;
  return {
    windowKey, windowSeconds, startUtc: AS_OF - windowSeconds, endUtc: AS_OF,
    totalSlots: 100, scoredSlots: 100, evaluatedSlots: 100, abstainedSlots: 0,
    missingActualSlots: 0, coveredSlots: 100, exceedanceCount: 0,
    coveragePct: 100, abstentionRatePct: 0, meanPinballKw: 1.2, normalizedPinballPct: 0.12,
    meanExcessKw: 150, meanExcessPct: 30, maxShortfallKw: 0, meanActualKw: 500,
  };
}

function makeBucket(bucketStartUtc: number, actualMinKw: number, actualMaxKw: number, forecastAtMaxActualKw: number | null) {
  return {
    bucketStartUtc, actualMinKw, actualMeanKw: (actualMinKw + actualMaxKw) / 2, actualMaxKw,
    forecastAtMaxActualKw, forecastMeanKw: forecastAtMaxActualKw, forecasterId: "persistence@1",
    exceedanceCount: 0, abstainedCount: 0, slotCount: 24,
  };
}

function makeSeries(overrides: Partial<ActiveModelSeriesPayload>): ActiveModelSeriesPayload {
  return {
    seriesId: "heatpump/fleet_total",
    label: "Heatpump Fleet Total",
    shortLabel: "Heatpump",
    source: "heatpump",
    level: "fleet_total",
    key: null,
    latestActualUtc: AS_OF,
    bucketSeconds: 7200,
    referenceMeanAbsActualKw: 500,
    referenceMeanActualKw: 500,
    windows: { "1h": emptyWindow("1h"), "24h": emptyWindow("24h"), "30d": emptyWindow("30d") },
    detail24h: [],
    hourly30d: [
      makeBucket(AS_OF - 10 * DAY, 320, 480, 620),
      makeBucket(AS_OF - 2 * DAY, 350, 520, 680),
      makeBucket(AS_OF - 7200, 360, 510, 660),
    ],
    exceedances30d: [],
    totalExceedances30d: 0,
    exceedancesTruncated: false,
    forwardOutlook: {
      startUtc: AS_OF + 300,
      endUtc: AS_OF + 7 * DAY,
      resolutionSeconds: 7200,
      slotCount: 168,
      latestOriginUtc: AS_OF,
      maxForecastKw: 1450,
      maxForecastUtc: AS_OF + 6 * DAY,
      meanForecastKw: 980,
      points: [],
      buckets: [
        { bucketStartUtc: AS_OF + DAY, forecastMinKw: 600, forecastMeanKw: 720, forecastMaxKw: 840, slotCount: 24, forecasterId: "persistence@1" },
        { bucketStartUtc: AS_OF + 6 * DAY, forecastMinKw: 1050, forecastMeanKw: 1260, forecastMaxKw: 1450, slotCount: 24, forecasterId: "mstl_remainder@1" },
      ],
    },
    ...overrides,
  };
}

const TIMELINE: readonly ActiveForecasterTimelineEntry[] = [
  { forecasterId: "persistence@1", modelName: "persistence", modelVersion: "1", effectiveFromUtc: AS_OF - 40 * DAY, effectiveFromPacific: "2026-11-12", recordedAtUtc: AS_OF - 40 * DAY, artifactId: null, reason: "init" },
  { forecasterId: "mstl_remainder@1", modelName: "mstl_remainder", modelVersion: "1", effectiveFromUtc: AS_OF - DAY, effectiveFromPacific: "2026-12-21", recordedAtUtc: AS_OF - DAY, artifactId: null, reason: "promoted" },
];

describe("forward outlook model and charts", () => {
  it("parses outlook mode and detects forward outlook presence", () => {
    expect(resolveActiveMode("outlook")).toBe("outlook");
    expect(hasSeriesForwardOutlook(makeSeries({}))).toBe(true);
    expect(hasSeriesForwardOutlook(makeSeries({ forwardOutlook: null }))).toBe(false);
  });

  it("builds normalized multi-series forward outlook including warming series", () => {
    const hp = makeSeries({});
    const warming = makeSeries({
      seriesId: "nyiso/total/NYCA",
      label: "NYISO Total",
      shortLabel: "NYCA",
      referenceMeanAbsActualKw: 16_000_000,
      hourly30d: [
        makeBucket(AS_OF - 5 * DAY, 14_000_000, 18_000_000, null),
      ],
      forwardOutlook: {
        startUtc: AS_OF + 300,
        endUtc: AS_OF + 7 * DAY,
        resolutionSeconds: 7200,
        slotCount: 24,
        latestOriginUtc: AS_OF,
        maxForecastKw: 21_000_000,
        maxForecastUtc: AS_OF + 6 * DAY,
        meanForecastKw: 19_500_000,
        points: [],
        buckets: [
          { bucketStartUtc: AS_OF + 6 * DAY, forecastMinKw: 18_500_000, forecastMeanKw: 19_500_000, forecastMaxKw: 21_000_000, slotCount: 24, forecasterId: "mstl_remainder@1" },
        ],
      },
    });
    const model = buildForwardOutlookModel([hp, warming], [hp.seriesId, warming.seriesId], "30d", AS_OF);
    expect(model.hasForward).toBe(true);
    expect(model.endUtc).toBeGreaterThan(AS_OF + 5 * DAY);
    expect(model.curves).toHaveLength(2);
    expect(model.curves[0].forwardPoints).toHaveLength(2);
    expect(model.curves[0].forwardPoints[1].pctOfMean).toBeCloseTo(290, 5);
    expect(model.curves[1].latestForecasterId).toBe("mstl_remainder@1");
    expect(findNearestPoint(model.curves[0].forwardPoints, AS_OF + 5.9 * DAY)?.forecasterId).toBe("mstl_remainder@1");
  });

  it("renders ForwardOutlookChart with Now zone, switch markers, readout, and peak summary", () => {
    const hp = makeSeries({});
    const model = buildForwardOutlookModel([hp], [hp.seriesId], "30d", AS_OF);
    const html = renderToStaticMarkup(
      createElement(ForwardOutlookChart, {
        model,
        timeline: TIMELINE,
        horizon: "1w",
        horizonSeconds: 7 * DAY,
        win: "30d",
        scrubIndex: Number.MAX_SAFE_INTEGER,
        timeZone: "UTC",
        onScrubIndex: () => undefined,
        onJumpToSingle: () => undefined,
      }),
    );
    expect(html).toContain('data-chart-mode="outlook"');
    expect(html).toContain('data-forward-zone="1"');
    expect(html).toContain("Now →");
    expect(html).toContain('data-forward-outlook="1"');
    expect(html).toContain('data-outlook-summary="1"');
    expect(html).toContain("Projected +1w Outlook");
    expect(html).toContain("mstl_remainder@1");
    expect(html).toContain("Promoted: mstl_remainder@1");
    expect(html).toContain("+1w Peak");
  });

  it("renders SingleSeriesChart with shaded Now zone, forward scrub readout, and aligned pinball zone", () => {
    const hp = makeSeries({});
    const model = buildSingleSeriesModel(hp, "30d", AS_OF, 0.999, true);
    const futureHtml = renderToStaticMarkup(
      createElement(SingleSeriesChart, {
        model,
        timeline: TIMELINE,
        horizonSeconds: 7 * DAY,
        seriesLabel: hp.label,
        win: "30d",
        showOutlook: true,
        scrubIndex: Number.MAX_SAFE_INTEGER,
        timeZone: "UTC",
        onScrubIndex: () => undefined,
      }),
    );
    expect(futureHtml).toContain('data-forward-zone="1"');
    expect(futureHtml).toContain('data-pinball-forward-zone="1"');
    expect(futureHtml).toContain('data-outlook-active="1"');
    expect(futureHtml).toContain("Projected q99.9");
    expect(futureHtml).toContain("Model mstl_remainder@1");
    expect(futureHtml).toContain("Awaiting actuals (forward outlook)");

    const historyHtml = renderToStaticMarkup(
      createElement(SingleSeriesChart, {
        model,
        timeline: TIMELINE,
        horizonSeconds: 7 * DAY,
        seriesLabel: hp.label,
        win: "30d",
        showOutlook: true,
        scrubIndex: 0,
        timeZone: "UTC",
        onScrubIndex: () => undefined,
      }),
    );
    expect(historyHtml).not.toContain('data-outlook-active="1"');
    expect(historyHtml).toContain("Actual");
    expect(historyHtml).toContain("Headroom");
  });
});
