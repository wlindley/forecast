import { describe, expect, it } from "vitest";
import { FakeLocationHash } from "../testing/fakes";
import { DEFAULT_SECTION_ID, HashRouter, formatHashRoute, parseHashRoute } from "./router";

describe("parseHashRoute and formatHashRoute", () => {
  it("defaults empty, root, and unsafe hashes to overview", () => {
    for (const raw of ["", "#", "#/", "#///", "#/../../etc", "#/Bad!Slug"]) {
      expect(parseHashRoute(raw)).toEqual({ sectionId: DEFAULT_SECTION_ID, query: {} });
    }
  });

  it("parses section slug and query parameters and round-trips cleanly", () => {
    const parsed = parseHashRoute("#/models?window=30d&source=nz_emi");
    expect(parsed).toEqual({
      sectionId: "models",
      query: { window: "30d", source: "nz_emi" },
    });
    expect(formatHashRoute(parsed)).toBe("#/models?source=nz_emi&window=30d");
    expect(formatHashRoute({ sectionId: "overview", query: {} })).toBe("#/");
    expect(formatHashRoute({ sectionId: "overview", query: { tab: "history" } })).toBe("#/?tab=history");
  });
});

describe("HashRouter", () => {
  it("navigates via LocationHashPort and notifies subscribers", () => {
    const port = new FakeLocationHash("#/overview");
    const router = new HashRouter(port);
    const seen: string[] = [];
    const unsubscribe = router.subscribe((route) => seen.push(formatHashRoute(route)));

    router.navigate("code_quality", { range: "30d" });
    expect(router.currentRoute()).toEqual({ sectionId: "code_quality", query: { range: "30d" } });
    expect(seen).toEqual(["#/code_quality?range=30d"]);

    unsubscribe();
    router.navigate("overview");
    expect(seen).toEqual(["#/code_quality?range=30d"]);
  });
});
