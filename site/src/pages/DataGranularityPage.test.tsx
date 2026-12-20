import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { filterAndSortRows, formatMetricValue } from "../components/granularityFormat";
import { parseDataGranularityPayload } from "../data/granularityValidator";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { DataGranularityPage } from "./DataGranularityPage";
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
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [420, 420, 420], comp: [99.5, 99.5, 99.5], r1hUp: [34.4, 34.4, 34.4] } },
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
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [4500000, 4500000, 4500000], comp: [100, 100, 100] } },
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
    ],
  };
}

const ENTRY = makeManifestEntry({ id: "data_granularity", category: "data", title: "Data Granularity", status: "pending", summary: "" });
const MANIFEST = makeManifest({ sections: [ENTRY] });

describe("DataGranularityPage", () => {
  it("renders pending state gracefully before first snapshot arrives", () => {
    const html = renderToStaticMarkup(<DataGranularityPage manifest={MANIFEST} entry={ENTRY} snapshot={null} onNavigate={() => {}} />);
    expect(html).toContain("Data Granularity");
    expect(html).toContain("Pending");
    expect(html).toContain("Awaiting first Data Granularity snapshot");
  });

  it("renders chart, overview, breakdown, formatted percentages, and CC BY 4.0 attribution", () => {
    const snap = makeSectionSnapshot({ sectionId: "data_granularity", category: "data", title: "Data Granularity", payload: makeGranularityPayload() });
    const html = renderToStaticMarkup(
      <DataGranularityPage manifest={MANIFEST} entry={ENTRY} snapshot={snap} onNavigate={() => {}} timeZone="UTC" />,
    );
    expect(html).toContain('data-series="ref"');
    expect(html).toContain('data-series="tgt"');
    expect(html).toContain('data-overview-row="ref"');
    expect(html).toContain('data-overview-level="entity"');
    expect(html).toContain('data-breakdown-key="OTA2201"');
    expect(html).not.toContain('data-breakdown-key="EMB001"');
    expect(html).toContain("99.5%");
    expect(html).toContain("CC BY 4.0");
    expect(html).toContain("no household IDs");
  });

  it("restores URL query selections and falls back cleanly on missing bookmarked keys", () => {
    const parsed = parseDataGranularityPayload(makeGranularityPayload());
    const restored = resolveGranularityView(parsed, {
      refLevel: "per_active_mean", level: "total", key: "total", win: "7d", scale: "raw", align: "local",
    });
    expect(restored.fallbackNotice).toBeNull();
    expect(selectionToQuery(restored.selection)).toEqual({
      refLevel: "per_active_mean", level: "total", key: "total", win: "7d", scale: "raw", align: "local",
    });
    const stale = resolveGranularityView(parsed, { level: "missing_lvl", key: "GONE999" });
    expect(stale.selection.level).toBe("entity");
    expect(stale.selection.key).toBe("OTA2201");
    expect(stale.fallbackNotice).toContain("missing_lvl");
    expect(stale.fallbackNotice).toContain("GONE999");

    const snap = makeSectionSnapshot({ sectionId: "data_granularity", category: "data", title: "Data Granularity", payload: makeGranularityPayload() });
    const html = renderToStaticMarkup(
      <DataGranularityPage manifest={MANIFEST} entry={ENTRY} snapshot={snap} onNavigate={() => {}} query={{ key: "GONE999" }} />,
    );
    expect(html).toContain('data-fallback-notice="1"');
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
