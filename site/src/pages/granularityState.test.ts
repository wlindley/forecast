import { describe, expect, it } from "vitest";
import { filterAndSortRows, formatMetricValue } from "../components/granularityFormat";
import { parseDataGranularityPayload } from "../data/granularityValidator";
import { resolveGranularityView, selectionToQuery } from "./granularityState";

function makeGranularityPayload(): Record<string, unknown> {
  return {
    schemaVersion: 1,
    anchorUtc: 1797487200,
    windows: {
      "7d": { startUtc: 1796882400, endUtc: 1797487200 },
      "30d": { startUtc: 1794895200, endUtc: 1797487200 },
    },
    traceGrid: { startUtc: 1794895200, stepSeconds: 3600, count: 4 },
    sources: [
      {
        sourceId: "heatpump",
        displayName: "HeatpumpMonitor.org",
        timezone: "Europe/London",
        attribution: "HeatpumpMonitor.org (OpenEnergyMonitor)",
        allowPublicEntityIds: false,
        defaultLevel: "fleet_total",
        levels: [
          {
            level: "fleet_total",
            label: "Fleet Total",
            guarded: true,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [420, 420, 420] } },
                rows: [{ key: "fleet_total", label: "Fleet Total", emb: false, actMin: 40, actMax: 48, min: 120, p50: 420, comp: 99.5, r1hUp: 34.4 }],
              },
              "7d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [430, 430, 430] } },
                rows: [{ key: "fleet_total", label: "Fleet Total", emb: false, actMin: 42, actMax: 48, min: 130, p50: 430, comp: 100.0, r1hUp: 36.1 }],
              },
            },
            traces: { fleet_total: [400, 420, 460, 430] },
          },
          {
            level: "per_active_mean",
            label: "Per-Active Mean",
            guarded: true,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [9.5, 9.5, 9.5] } },
                rows: [{ key: "per_active_mean", label: "Per-Active Mean", emb: false, actMin: 40, actMax: 48, min: 3.1, p50: 9.5, comp: 99.5, r1hUp: 35.0 }],
              },
            },
            traces: { per_active_mean: [9.0, 9.5, 10.4, 9.8] },
          },
        ],
      },
      {
        sourceId: "nz_emi",
        displayName: "NZ EMI Grid",
        timezone: "Pacific/Auckland",
        attribution: "Electricity Authority Te Mana Hiko (CC BY 4.0)",
        allowPublicEntityIds: true,
        defaultLevel: "entity",
        levels: [
          {
            level: "total",
            label: "Total",
            guarded: true,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [4500000, 4500000, 4500000] } },
                rows: [{ key: "total", label: "New Zealand", emb: false, actMin: 180, actMax: 185, min: 3200000, p50: 4500000, comp: 100, r1hUp: 11.2 }],
              },
            },
            traces: { total: [4300000, 4500000, 4800000, 4600000] },
          },
          {
            level: "entity",
            label: "GXP Substation",
            guarded: false,
            windows: {
              "30d": {
                overview: { total: 3, eligible: 2, incomplete: 0, negP50: 0, embedded: 1, metrics: { p50: [12000, 5000, 25000], r1hUp: [28.0, 15.0, 42.0] } },
                rows: [
                  { key: "OTA2201", label: "Otahuhu 220kV", emb: false, actMin: 1, actMax: 1, min: 8000, p50: 15000, comp: 99.8, r1hUp: 24.5, r1h: 0.91 },
                  { key: "EMB001", label: "Embedded Gen", emb: true, actMin: 1, actMax: 1, min: -500, p50: 200, comp: 98.0, r1hUp: 55.0, r1h: null },
                  { key: "NEG001", label: "Export GXP", emb: false, actMin: 1, actMax: 1, min: -100, p50: 1200, comp: 85.0, r1hUp: null, r1h: 0.72 },
                ],
              },
            },
            traces: { OTA2201: [14000, 15000, 17500, 15500] },
          },
        ],
      },
      {
        sourceId: "nyiso",
        displayName: "NYISO (5m Real-Time Load)",
        timezone: "America/New_York",
        attribution: "NYISO",
        allowPublicEntityIds: true,
        defaultLevel: "zone",
        levels: [
          {
            level: "total",
            label: "NYCA Total",
            guarded: true,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [18000000, 18000000, 18000000] } },
                rows: [{ key: "NYCA", label: "NYCA Total", emb: false, actMin: 11, actMax: 11, min: 12000000, p50: 18000000, comp: 100, r1hUp: 8.5 }],
              },
            },
            traces: { NYCA: [17000000, 18000000, 19500000, 18200000] },
          },
          {
            level: "zone",
            label: "Load Zone",
            guarded: false,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [5500000, 5500000, 5500000] } },
                rows: [{ key: "N.Y.C.", label: "New York City (Zone J)", emb: false, actMin: 1, actMax: 1, min: 3800000, p50: 5500000, comp: 100, r1hUp: 9.2 }],
              },
            },
            traces: { "N.Y.C.": [5000000, 5500000, 6100000, 5600000] },
          },
        ],
      },
    ],
  };
}

describe("granularityState and granularityFormat", () => {
  it("restores URL query selections and falls back cleanly on missing bookmarked keys", () => {
    const parsed = parseDataGranularityPayload(makeGranularityPayload());
    const restored = resolveGranularityView(parsed, {
      refLevel: "per_active_mean", level: "total", key: "total", win: "7d", scale: "raw", align: "local",
    });
    expect(restored.fallbackNotice).toBeNull();
    expect(selectionToQuery(restored.selection)).toEqual({
      refSrc: "heatpump", refLevel: "per_active_mean", src: "nz_emi", level: "total", key: "total", win: "7d", scale: "raw", align: "local",
    });
    const nyisoView = resolveGranularityView(parsed, { refSrc: "nz_emi", refLevel: "total", src: "nyiso", key: "N.Y.C." });
    expect(nyisoView.fallbackNotice).toBeNull();
    expect(nyisoView.refSource?.sourceId).toBe("nz_emi");
    expect(nyisoView.tgtSource?.sourceId).toBe("nyiso");
    expect(nyisoView.selection.level).toBe("zone");
    expect(nyisoView.selection.key).toBe("N.Y.C.");
    const stale = resolveGranularityView(parsed, { refSrc: "bad_ref", src: "bad_src", level: "missing_lvl", key: "GONE999" });
    expect(stale.selection.refSrc).toBe("heatpump");
    expect(stale.selection.src).toBe("nz_emi");
    expect(stale.selection.level).toBe("entity");
    expect(stale.selection.key).toBe("OTA2201");
    expect(stale.fallbackNotice).toContain("bad_ref");
    expect(stale.fallbackNotice).toContain("bad_src");
    expect(stale.fallbackNotice).toContain("missing_lvl");
    expect(stale.fallbackNotice).toContain("GONE999");
  });

  it("filters embedded, negative min, thresholds, search, and sorts nulls last", () => {
    const parsed = parseDataGranularityPayload(makeGranularityPayload());
    const rows = parsed.sources[1].levels[1].windows["30d"]!.rows;
    expect(formatMetricValue(99.5, "pct")).toBe("99.5%");
    const nonEmb = filterAndSortRows(rows, { search: "", minP50: null, minCompPct: null, hideEmbedded: true, hideNegativeMin: false, sortKey: "r1hUp", sortDir: "desc" });
    expect(nonEmb.map((r) => r.key)).toEqual(["OTA2201", "NEG001"]);
    const clean = filterAndSortRows(rows, { search: "", minP50: 1000, minCompPct: 95, hideEmbedded: false, hideNegativeMin: true, sortKey: "r1hUp", sortDir: "asc" });
    expect(clean.map((r) => r.key)).toEqual(["OTA2201"]);
    const searched = filterAndSortRows(rows, { search: "embed", minP50: null, minCompPct: null, hideEmbedded: false, hideNegativeMin: false, sortKey: "r1h", sortDir: "asc" });
    expect(searched.map((r) => r.key)).toEqual(["EMB001"]);
  });
});
