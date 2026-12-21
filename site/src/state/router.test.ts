import { describe, expect, it } from "vitest";
import { FakeLocationHash } from "../testing/fakes";
import { DEFAULT_SECTION_ID, HashRouter, formatHashRoute, parseHashRoute } from "./router";

describe("parseHashRoute and formatHashRoute", () => {
  it("defaults empty, root, and unsafe hashes to forecast", () => {
    expect(DEFAULT_SECTION_ID).toBe("forecast");
    for (const raw of ["", "#", "#/", "#///", "#/../../etc", "#/Bad!Slug"]) {
      expect(parseHashRoute(raw)).toEqual({ sectionId: DEFAULT_SECTION_ID, query: {} });
    }
  });

  it("parses section slug and query parameters and round-trips cleanly", () => {
    const parsed = parseHashRoute("#/data?tab=slas&feed=nz_emi");
    expect(parsed).toEqual({
      sectionId: "data",
      query: { tab: "slas", feed: "nz_emi" },
    });
    expect(formatHashRoute(parsed)).toBe("#/data?feed=nz_emi&tab=slas");
    expect(formatHashRoute({ sectionId: "forecast", query: {} })).toBe("#/");
    expect(formatHashRoute({ sectionId: "forecast", query: { horizon: "1w" } })).toBe("#/?horizon=1w");
  });
});

describe("HashRouter", () => {
  it("navigates via LocationHashPort and notifies subscribers", () => {
    const port = new FakeLocationHash("#/forecast");
    const router = new HashRouter(port);
    const seen: string[] = [];
    const unsubscribe = router.subscribe((route) => seen.push(formatHashRoute(route)));

    router.navigate("quality", { tab: "dag" });
    expect(router.currentRoute()).toEqual({ sectionId: "quality", query: { tab: "dag" } });
    expect(seen).toEqual(["#/quality?tab=dag"]);

    unsubscribe();
    router.navigate("forecast");
    expect(seen).toEqual(["#/quality?tab=dag"]);
  });
});
