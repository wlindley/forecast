import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ModelsTrace } from "../../data/types";
import { makeSampleModelsPayload, MODELS_RUN_COMPLETED_UTC } from "../../testing/fixtures";
import { buildModelCompareData, resolveCompareSeriesIds } from "./compareModel";
import { buildForecastLeaderboard, resolveComparePair, sortForecastLeaderboard } from "./leaderboardModel";
import { ModelComparePanel } from "./ModelComparePanel";

function makeTrace(alias: string, forecasts: readonly number[]): ModelsTrace {
  const end = MODELS_RUN_COMPLETED_UTC;
  return {
    seriesId: "heatpump:fleet_total",
    modelAlias: alias,
    horizonSeconds: 3600,
    targetQuantile: 0.999,
    detailTail: [
      { tsUtc: end - 3600, actualKw: 810, forecastKw: forecasts[0], baselineKw: 815, isExceedance: 810 > forecasts[0] },
      { tsUtc: end - 1800, actualKw: 845, forecastKw: forecasts[1], baselineKw: 825, isExceedance: 845 > forecasts[1] },
      { tsUtc: end, actualKw: 820, forecastKw: forecasts[2], baselineKw: 828, isExceedance: 820 > forecasts[2] },
    ],
    hourly: [],
    exceedances: [],
    totalExceedances: 0,
    exceedancesTruncated: false,
  };
}

describe("ModelComparePanel and compareModel", () => {
  it("aligns Model A and Model B traces with breach counts and pinball diff", () => {
    const traceA = makeTrace("margin_v2", [830, 840, 835]);
    const traceB = makeTrace("persistence", [805, 825, 830]);
    const cmp = buildModelCompareData(traceA, traceB, 0.999);
    expect(cmp.points).toHaveLength(3);
    expect(cmp.breachesA).toBe(1);
    expect(cmp.breachesB).toBe(2);
    expect(cmp.meanPinballAKw).not.toBeNull();
    expect(cmp.meanPinballBKw).not.toBeNull();
    expect(cmp.meanPinballAKw!).toBeLessThan(cmp.meanPinballBKw!);
  });

  it("resolves compare pair from query params or defaults to champion vs challenger", () => {
    const payload = makeSampleModelsPayload();
    const rows = buildForecastLeaderboard(payload.leaderboard, payload.latestRun, "margin_v2");
    expect(resolveComparePair(rows, undefined, undefined, undefined)).toEqual(["margin_v2", "persistence"]);
    expect(resolveComparePair(rows, "persistence", "margin_v2", undefined)).toEqual(["persistence", "margin_v2"]);
    expect(resolveComparePair(rows, undefined, undefined, "persistence,margin_v2")).toEqual(["persistence", "margin_v2"]);
  });

  it("keeps default Compare B stable in canonical wQL order regardless of leaderboard sort column", () => {
    const base = makeSampleModelsPayload();
    const fastSlowWql = {
      ...base.leaderboard[0],
      modelAlias: "fast_weak",
      modelName: "fast_weak",
      normalizedPinballPct: 0.25,
      pinballSkillScore: 0.95,
      fitSeconds: 0.05,
      predictSeconds: 0.05,
    };
    const strongChallenger = {
      ...base.leaderboard[0],
      modelAlias: "runner_up",
      modelName: "runner_up",
      normalizedPinballPct: 0.042,
      pinballSkillScore: 0.35,
      fitSeconds: 8.0,
      predictSeconds: 2.0,
    };
    const rows = buildForecastLeaderboard([...base.leaderboard, fastSlowWql, strongChallenger], base.latestRun, "margin_v2");
    const byTimeAsc = sortForecastLeaderboard(rows, "runtimeSeconds", "asc");
    const bySkillDesc = sortForecastLeaderboard(rows, "pinballSkillScore", "desc");
    const byWqlDesc = sortForecastLeaderboard(rows, "normalizedPinballPct", "desc");

    expect(byTimeAsc[0].modelAlias).toBe("fast_weak");
    expect(bySkillDesc[0].modelAlias).toBe("fast_weak");
    expect(resolveComparePair(byTimeAsc, undefined, undefined, undefined)).toEqual(["margin_v2", "runner_up"]);
    expect(resolveComparePair(bySkillDesc, undefined, undefined, undefined)).toEqual(["margin_v2", "runner_up"]);
    expect(resolveComparePair(byWqlDesc, undefined, undefined, undefined)).toEqual(["margin_v2", "runner_up"]);
  });

  it("renders Actual + Model A + Model B chart, scorecard, readout, and synced pinball diff", () => {
    const payload = makeSampleModelsPayload();
    const rows = buildForecastLeaderboard(payload.leaderboard, payload.latestRun, "margin_v2");
    const traceA = makeTrace("margin_v2", [830, 840, 835]);
    const traceB = makeTrace("persistence", [805, 825, 830]);
    const seriesIds = resolveCompareSeriesIds([traceA, traceB], payload.leaderboard, "margin_v2", "persistence");

    const html = renderToStaticMarkup(
      <ModelComparePanel
        horizon="1h"
        rows={rows}
        modelA="margin_v2"
        modelB="persistence"
        seriesIds={seriesIds}
        activeSeriesId={seriesIds[0]}
        traceA={traceA}
        traceB={traceB}
        targetQuantile={0.999}
        loadingTraces={false}
        onChangeModelA={() => {}}
        onChangeModelB={() => {}}
        onChangeSeries={() => {}}
      />,
    );

    expect(html).toContain('data-model-compare="1"');
    expect(html).toContain('data-compare-scorecard="1"');
    expect(html).toContain('data-compare-readout="1"');
    expect(html).toContain('data-compare-pinball="1"');
    expect(html).toContain("margin_v2");
    expect(html).toContain("persistence");
    expect(html).toContain("Disagreement band");
    expect(html).toContain("A / B Breach rug");
    expect(html).not.toContain("● breach");
    expect(html).not.toContain("◆ breach");
    expect(html).toContain("Expand");
    expect(html).not.toContain("gs://");

    const mainSvgStart = html.indexOf("<svg ");
    const mainSvg = html.slice(mainSvgStart, html.indexOf("</svg>", mainSvgStart) + 6);
    const trackAMatch = mainSvg.match(/<g data-breach-rug-a="1">[\s\S]*?<\/g>/);
    const trackBMatch = mainSvg.match(/<g data-breach-rug-b="1">[\s\S]*?<\/g>/);
    expect(trackAMatch).not.toBeNull();
    expect(trackBMatch).not.toBeNull();
    expect((trackAMatch![0].match(/<line\b/g) ?? []).length).toBe(1);
    expect((trackBMatch![0].match(/<line\b/g) ?? []).length).toBe(2);
    expect((mainSvg.match(/<circle\b/g) ?? []).length).toBe(3);
  });
});
