import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  EXPLORER_PRESETS,
  EXPLORER_ROW_CAP,
  autoZoomCompletenessBounds,
  classifyBackupAge,
  columnsForPreset,
  summarizePipelineKpis,
} from "../components/data/dataModels";
import { GRANULARITY_METRIC_KEYS } from "../data/granularityTypes";
import { makeSamplePipelineHealthPayload } from "../data/pipelineHealthValidator.test";
import { parsePipelineHealthPayload } from "../data/validators";
import { buildSystemHealthSummary } from "../state/triage";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { DataPage } from "./DataPage";
import type { ViewPageProps } from "./pageProps";

const HERE = dirname(fileURLToPath(import.meta.url));

function makeManyGxpRows(count: number): readonly Record<string, unknown>[] {
  const rows: Record<string, unknown>[] = [];
  for (let i = 1; i <= count; i += 1) {
    const key = `GXP${String(i).padStart(3, "0")}`;
    rows.push({
      key, label: `Substation ${key}`, emb: false, actMin: 1, actMax: 1, min: 400 + i,
      p50: 1000 + i * 50, lf: 0.65, cv: 0.14, p95: 1.4, p99: 1.6, p999: 1.8, peak: 1.9, tail: 1.3,
      s5: 4.5, r1hUp: 25 + i, r1h: 0.9, r24h: 0.85, r2: 0.72, d24: 18.0, comp: 99.6, gap: 5, flat: 0.4, neg: 0,
    });
  }
  return rows;
}

function makeSampleGranularityPayload(rowCount = 18): Record<string, unknown> {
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
        sourceId: "heatpump", displayName: "HeatpumpMonitor.org", timezone: "Europe/London",
        attribution: "HeatpumpMonitor.org", allowPublicEntityIds: false, defaultLevel: "fleet_total",
        levels: [{
          level: "fleet_total", label: "Fleet Total", guarded: true,
          windows: {
            "30d": {
              overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [420, 420, 420] } },
              rows: [{ key: "fleet_total", label: "Fleet Total", emb: false, actMin: 40, actMax: 48, min: 120, p50: 420, comp: 99.5, r1hUp: 34.4 }],
            },
          },
          traces: { fleet_total: [400, 420, 460, 430] },
        }],
      },
      {
        sourceId: "nz_emi", displayName: "NZ EMI Grid", timezone: "Pacific/Auckland",
        attribution: "Electricity Authority (CC BY 4.0)", allowPublicEntityIds: true, defaultLevel: "entity",
        levels: [{
          level: "entity", label: "GXP Substation", guarded: false,
          windows: {
            "30d": {
              overview: { total: rowCount, eligible: rowCount, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [1500, 1000, 2000] } },
              rows: makeManyGxpRows(rowCount),
            },
          },
          traces: { GXP001: [1100, 1200, 1450, 1300] },
        }],
      },
    ],
  };
}

function makeProps(overrides: Partial<ViewPageProps> = {}): ViewPageProps {
  const manifest = makeManifest({
    sections: [
      makeManifestEntry({ id: "pipeline_health", category: "pipeline", title: "Pipeline Health" }),
      makeManifestEntry({ id: "data_granularity", category: "data", title: "Data Granularity" }),
    ],
  });
  const nowMs = Date.parse("2026-12-12T12:00:00Z");
  const sections = overrides.sections ?? {
    pipeline_health: makeSectionSnapshot({
      sectionId: "pipeline_health", category: "pipeline", title: "Pipeline Health",
      payload: makeSamplePipelineHealthPayload(),
      history: [
        { pointId: "p1", timestamp: "2026-12-11T04:00:00Z", metrics: { backupAgeSeconds: 54000 } },
        { pointId: "p2", timestamp: "2026-12-12T04:00:00Z", metrics: { backupAgeSeconds: 63000 } },
      ],
    }),
    data_granularity: makeSectionSnapshot({
      sectionId: "data_granularity", category: "data", title: "Data Granularity",
      payload: makeSampleGranularityPayload(),
    }),
  };
  return {
    manifest,
    sections,
    traces: {},
    health: buildSystemHealthSummary(manifest, sections, nowMs),
    query: {},
    nowMs,
    timeZone: "UTC",
    onNavigate: () => {},
    onQueryChange: () => {},
    onLoadCompanion: () => {},
    onLoadTrace: () => {},
    ...overrides,
  };
}

describe("DataPage & dataModels", () => {
  it("uses real backup warnAfterSeconds/staleAfterSeconds instead of hardcoded 30h", () => {
    expect(classifyBackupAge(24 * 3600, 20 * 3600, 48 * 3600)).toBe("warn");
    expect(classifyBackupAge(32 * 3600, 40 * 3600, 72 * 3600)).toBe("ok");
    expect(classifyBackupAge(50 * 3600, 20 * 3600, 48 * 3600)).toBe("stale");
    expect(autoZoomCompletenessBounds([
      { date: "2026-12-10", expectedSlots: 288, validSlots: 286, completenessPct: 99.3, activeEntities: 40 },
    ])).toEqual([90, 100]);
    expect(autoZoomCompletenessBounds([
      { date: "2026-12-10", expectedSlots: 288, validSlots: 240, completenessPct: 83.3, activeEntities: 40 },
    ])).toEqual([80, 100]);
  });

  it("renders SLAs mode KPIs, compact op-rows, InspectorShell, scrubbable trends, and Tier-3 drawers", () => {
    const html = renderToStaticMarkup(<DataPage {...makeProps({ query: { tab: "slas", feed: "nz_emi" } })} />);
    expect(html).toContain('data-view-page="data"');
    expect(html).toContain("Feeds Healthy");
    expect(html).toContain("Latest Backup Age");
    expect(html).toContain("SLA 1.3d / 2.0d");
    expect(html).toContain('data-feed-row="heatpump"');
    expect(html).toContain('data-feed-row="nz_emi"');
    expect(html).toContain('data-feed-row="backup"');
    expect(html).toContain("Feed SLA Inspector");
    expect(html).toContain("Check Forecast Impact");
    expect(html).toContain('data-scrub-surface="1"');
    expect(html).toContain("Ingest Run Log");
    expect(html).toContain("Parity Audit");
    expect(html).toContain("Backup History");

    const parsed = parsePipelineHealthPayload(makeSamplePipelineHealthPayload());
    const kpi = summarizePipelineKpis(parsed);
    expect(kpi.healthyFeeds).toBe(2);
    expect(kpi.pollErrors24h).toBe(1);
    expect(kpi.worstComp24hPct).toBeCloseTo(83.33, 2);
  });

  it("renders Explorer mode with 4 curated presets covering all 18 metrics, top-15 cap, scrub chart, and Series Dossier", () => {
    const covered = new Set(EXPLORER_PRESETS.flatMap((p) => p.keys));
    for (const k of GRANULARITY_METRIC_KEYS) expect(covered.has(k)).toBe(true);
    for (const p of EXPLORER_PRESETS) {
      const cols = columnsForPreset(p.id);
      expect(cols.length).toBeGreaterThanOrEqual(4);
      expect(cols.length).toBeLessThanOrEqual(5);
    }

    const cappedHtml = renderToStaticMarkup(<DataPage {...makeProps({ query: { tab: "explorer", preset: "tails" } })} />);
    expect(cappedHtml).toContain('data-series="ref"');
    expect(cappedHtml).toContain('data-series="tgt"');
    expect(cappedHtml).toContain('data-scrub-surface="1"');
    expect(cappedHtml).toContain("Filters ▾");
    expect(cappedHtml).toContain(`Showing ${EXPLORER_ROW_CAP} of 18`);
    expect(cappedHtml).toContain("Show all (18)");
    expect(cappedHtml).toContain("Series Dossier");
    expect(cappedHtml).toContain("Electricity Authority (CC BY 4.0)");

    const fullHtml = renderToStaticMarkup(<DataPage {...makeProps({ query: { tab: "explorer", all: "1" } })} />);
    expect(fullHtml).toContain("Showing 18 of 18");
    expect(fullHtml).toContain(`Show top ${EXPLORER_ROW_CAP}`);
  });

  it("matches Explorer readout colors (.ro-ref / .ro-tgt), marks clickable breakdown rows, and prevents SLA mid-date wraps", () => {
    const expHtml = renderToStaticMarkup(<DataPage {...makeProps({ query: { tab: "explorer" } })} />);
    expect(expHtml).toContain('<span class="ro-ref">Ref (');
    expect(expHtml).toContain('<span class="ro-tgt">Tgt (');
    expect(expHtml).not.toContain('<span class="ro-act">Ref (');
    expect(expHtml).not.toContain('<span class="ro-q">Tgt (');
    expect(expHtml).toMatch(/<tr class="is-clickable[^"]*" data-breakdown-key="GXP018"/);

    const slasHtml = renderToStaticMarkup(<DataPage {...makeProps({ query: { tab: "slas" } })} />);
    expect(slasHtml).toContain('<span class="nowrap-inline">UTC 2026-12-12</span>');
    expect(slasHtml).toContain('<span class="tier3-chev" aria-hidden="true">▾</span>');
  });

  it("renders graceful pending cards when data snapshots are unavailable", () => {
    const slasHtml = renderToStaticMarkup(<DataPage {...makeProps({ sections: {}, query: { tab: "slas" } })} />);
    expect(slasHtml).toContain("Awaiting first Data Pipeline Health snapshot");
    const expHtml = renderToStaticMarkup(<DataPage {...makeProps({ sections: {}, query: { tab: "explorer" } })} />);
    expect(expHtml).toContain("Awaiting first Data Granularity snapshot");
  });

  it("enforces zero hardcoded color literals in domains.css", () => {
    const css = readFileSync(join(HERE, "../components/domains.css"), "utf8");
    expect(css).not.toMatch(/#[0-9a-fA-F]{3,8}\b/);
    expect(css).not.toMatch(/\brgba?\(/i);
    expect(css).not.toMatch(/\/\*/);
  });

  it("renders all 3 sources in SourceSummaryDeck and exposes source selectors in Explorer", () => {
    const ph = makeSamplePipelineHealthPayload();
    const sources = ph.sources as Record<string, unknown>[];
    sources.push({
      ...sources[1],
      sourceId: "nyiso",
      displayName: "NYISO (5m Real-Time Load)",
      entityCount: 11,
    });
    const gran = makeSampleGranularityPayload(2);
    (gran.sources as Record<string, unknown>[]).push({
      sourceId: "nyiso",
      displayName: "NYISO (5m Real-Time Load)",
      timezone: "America/New_York",
      attribution: "NYISO",
      allowPublicEntityIds: true,
      defaultLevel: "zone",
      levels: [{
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
      }],
    });
    const sections = {
      pipeline_health: makeSectionSnapshot({ sectionId: "pipeline_health", category: "pipeline", title: "Pipeline Health", payload: ph }),
      data_granularity: makeSectionSnapshot({ sectionId: "data_granularity", category: "data", title: "Data Granularity", payload: gran }),
    };
    const slasHtml = renderToStaticMarkup(<DataPage {...makeProps({ sections, query: { tab: "slas" } })} />);
    const deckStart = slasHtml.indexOf('data-source-summary-deck="1"');
    expect(deckStart).toBeGreaterThan(-1);
    const deckSlice = slasHtml.slice(deckStart, slasHtml.indexOf("</div>", slasHtml.indexOf("NYISO (5m Real-Time Load)", deckStart)));
    expect(deckSlice).toContain("HeatpumpMonitor.org");
    expect(deckSlice).toContain("NYISO (5m Real-Time Load)");
    const expHtml = renderToStaticMarkup(<DataPage {...makeProps({ sections, query: { tab: "explorer", source: "nyiso" } })} />);
    expect(expHtml).toContain('aria-label="Reference source"');
    expect(expHtml).toContain('aria-label="Target source"');
    expect(expHtml).toContain('value="nyiso"');
    expect(expHtml).toContain("New York City (Zone J)");
  });
});
