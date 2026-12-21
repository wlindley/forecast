import { describe, expect, it } from "vitest";
import { parseHashRoute } from "./router";
import { DEFAULT_VIEW_ID, VIEW_IDS, VIEW_META, isViewId, mergeQuery, normalizeRoute } from "./viewRoutes";

describe("viewRoutes", () => {
  it("defines all 4 canonical views with shortcuts and required manifest sections", () => {
    expect(DEFAULT_VIEW_ID).toBe("forecast");
    expect(VIEW_IDS).toEqual(["forecast", "data", "quality", "ops"]);
    expect(VIEW_META.forecast.sectionIds).toEqual(["active_model", "models"]);
    expect(VIEW_META.data.sectionIds).toEqual(["pipeline_health", "data_granularity"]);
    expect(VIEW_META.quality.sectionIds).toEqual(["code_review", "code_quality"]);
    expect(VIEW_META.ops.sectionIds).toContain("ops_harness");
    expect(VIEW_META.ops.sectionIds).toContain("overview");
    expect(VIEW_META.ops.sectionIds).toContain("active_model");
    expect(isViewId("forecast")).toBe(true);
    expect(isViewId("overview")).toBe(false);
  });

  it("maps root and canonical views without redirect", () => {
    expect(normalizeRoute(parseHashRoute("#/"))).toEqual({
      viewId: "forecast",
      query: {},
      redirected: false,
    });
    expect(normalizeRoute(parseHashRoute("#/quality?tab=dag&pkg=forecasting"))).toEqual({
      viewId: "quality",
      query: { tab: "dag", pkg: "forecasting" },
      redirected: false,
    });
  });

  it("redirects all 8 legacy section routes with default sub-tabs while preserving query params", () => {
    const cases: readonly [string, string, Record<string, string>][] = [
      ["#/active_model", "forecast", { ftab: "active" }],
      ["#/models?horizon=1w", "forecast", { ftab: "leaderboard", horizon: "1w" }],
      ["#/pipeline_health", "data", { tab: "slas" }],
      ["#/data_granularity?win=7d", "data", { tab: "explorer", win: "7d" }],
      ["#/code_review", "quality", { tab: "bars" }],
      ["#/code_quality", "quality", { tab: "conformance" }],
      ["#/ops_harness", "ops", { tab: "spend" }],
      ["#/overview", "ops", { tab: "triage" }],
    ];
    for (const [hash, expectedView, expectedQuery] of cases) {
      expect(normalizeRoute(parseHashRoute(hash))).toEqual({
        viewId: expectedView,
        query: expectedQuery,
        redirected: true,
      });
    }
    expect(normalizeRoute(parseHashRoute("#/models?ftab=compare"))).toEqual({
      viewId: "forecast",
      query: { ftab: "compare" },
      redirected: true,
    });
    expect(normalizeRoute(parseHashRoute("#/nonexistent_route"))).toEqual({
      viewId: "forecast",
      query: {},
      redirected: true,
    });
  });

  it("merges query patches and removes null or empty entries", () => {
    expect(mergeQuery({ horizon: "1h", mode: "blended" }, { mode: "multi", inspect: "model:a" })).toEqual({
      horizon: "1h",
      mode: "multi",
      inspect: "model:a",
    });
    expect(mergeQuery({ horizon: "1h", inspect: "model:a" }, { inspect: null, horizon: "" })).toEqual({});
  });
});
