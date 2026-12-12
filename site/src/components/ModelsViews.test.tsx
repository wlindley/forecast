import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleModelsPayload } from "../testing/fixtures";
import {
  DEFAULT_SORT_DIR,
  filterBySlice,
  findMatchingTrace,
  formatHorizonLabel,
  sortLeaderboard,
  traceKeyOf,
} from "./modelsLeaderboard";
import { ModelsLeaderboardCard, ModelsTracePanel, RecentRunsCard } from "./ModelsViews";

describe("modelsLeaderboard helpers", () => {
  const payload = makeSampleModelsPayload();

  it("filters leaderboard rows by series, horizon, and quantile", () => {
    const all = filterBySlice(payload.leaderboard, {
      seriesId: null, horizonSeconds: null, targetQuantile: null,
    });
    expect(all).toHaveLength(3);

    const bySeries = filterBySlice(payload.leaderboard, {
      seriesId: "nz_emi:total:NZ", horizonSeconds: null, targetQuantile: null,
    });
    expect(bySeries).toHaveLength(1);
    expect(bySeries[0].horizonSeconds).toBe(14400);

    const byHorizon = filterBySlice(payload.leaderboard, {
      seriesId: null, horizonSeconds: 3600, targetQuantile: 0.999,
    });
    expect(byHorizon).toHaveLength(2);
    expect(formatHorizonLabel(3600)).toBe("1h");
    expect(formatHorizonLabel(1800)).toBe("30m");
  });

  it("sorts by pinball, coverage, skill, runtime, and places nulls last in both directions", () => {
    const withNull = [
      ...payload.leaderboard.slice(0, 2),
      { ...payload.leaderboard[0], modelAlias: "abstained_model", meanPinballKw: null, coveragePct: null },
    ];
    const ascPinball = sortLeaderboard(withNull, "meanPinballKw", DEFAULT_SORT_DIR.meanPinballKw);
    expect(ascPinball.map((r) => r.modelAlias)).toEqual(["margin_v2", "persistence", "abstained_model"]);

    const descPinball = sortLeaderboard(withNull, "meanPinballKw", "desc");
    expect(descPinball.map((r) => r.modelAlias)).toEqual(["persistence", "margin_v2", "abstained_model"]);

    const descCov = sortLeaderboard(withNull, "coveragePct", DEFAULT_SORT_DIR.coveragePct);
    expect(descCov.map((r) => r.modelAlias)).toEqual(["margin_v2", "persistence", "abstained_model"]);

    const ascRuntime = sortLeaderboard(payload.leaderboard.slice(0, 2), "runtimeSeconds", "asc");
    expect(ascRuntime.map((r) => r.modelAlias)).toEqual(["persistence", "margin_v2"]);
  });

  it("matches selected trace or falls back to first available trace", () => {
    const key = traceKeyOf(payload.traces[0]);
    expect(findMatchingTrace(payload.traces, key)?.modelAlias).toBe("margin_v2");
    expect(findMatchingTrace(payload.traces, "missing|key|3600|0.999")?.modelAlias).toBe("margin_v2");
    expect(findMatchingTrace([], key)).toBeNull();
  });
});

describe("ModelsViews components", () => {
  const payload = makeSampleModelsPayload();

  it("renders ModelsLeaderboardCard with sort indicators, artifact IDs, and GCS badges", () => {
    const traceKeys = new Set(payload.traces.map(traceKeyOf));
    const html = renderToStaticMarkup(
      <ModelsLeaderboardCard
        entries={payload.leaderboard}
        sortKey="meanPinballKw"
        sortDir="asc"
        onSort={() => {}}
        selectedTraceKey={traceKeyOf(payload.traces[0])}
        availableTraceKeys={traceKeys}
        onSelectTrace={() => {}}
      />,
    );
    expect(html).toContain('aria-sort="ascending"');
    expect(html).toContain('data-artifact-badge="nightly-margin_v2-20261211"');
    expect(html).toContain('data-gcs-badge="1"');
    expect(html).toContain('data-artifact-badge="nightly-margin_v2-nz"');
    expect(html).toContain("row--selected");
  });

  it("renders ModelsTracePanel in detail and hourly modes in local time with truncation notice", () => {
    const trace = payload.traces[0];
    const detailHtml = renderToStaticMarkup(
      <ModelsTracePanel trace={trace} viewMode="detail" onViewModeChange={() => {}} timeZone="America/New_York" />,
    );
    expect(detailHtml).toContain("5m Actual");
    expect(detailHtml).toContain("Persistence Baseline");
    expect(detailHtml).toContain("Axis in local time (America/New_York)");
    expect(detailHtml).toContain("2026-12-11 14:30 EST");
    expect(detailHtml).not.toContain("Pacific Time");
    expect(detailHtml).toContain('data-exceedance-marker="1"');
    expect(detailHtml).not.toContain("Showing top");

    const truncTrace = { ...trace, totalExceedances: 312, exceedancesTruncated: true };
    const hourlyHtml = renderToStaticMarkup(
      <ModelsTracePanel trace={truncTrace} viewMode="hourly" onViewModeChange={() => {}} timeZone="America/Los_Angeles" />,
    );
    expect(hourlyHtml).toContain("Hourly Peak Actual");
    expect(hourlyHtml).toContain("Hourly Min–Max Band");
    expect(hourlyHtml).toContain("Axis in local time (America/Los_Angeles)");
    expect(hourlyHtml).toContain("Showing top 1 of 312 exceedances by shortfall.");
  });

  it("renders RecentRunsCard with local timestamps, UTC tooltips, and best-model metrics", () => {
    const html = renderToStaticMarkup(<RecentRunsCard runs={payload.recentRuns} timeZone="America/New_York" />);
    expect(html).toContain("Recent Runs History");
    expect(html).toContain("<th>Completed</th>");
    expect(html).not.toContain("(PT)");
    expect(html).toContain("run-train-20261211");
    expect(html).toContain("run-verify-20261210");
    expect(html).toContain("2026-12-11 15:00 EST");
    expect(html).toContain('title="2026-12-11T20:00:00Z"');
    expect(html).toContain("0.310 kW");
    expect(html).toContain("99.94%");

    const pacificHtml = renderToStaticMarkup(<RecentRunsCard runs={payload.recentRuns} timeZone="America/Los_Angeles" />);
    expect(pacificHtml).toContain("2026-12-11 12:00 PST");
  });
});
