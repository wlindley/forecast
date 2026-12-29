import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ActiveModelPayload, ActiveModelSeriesPayload, SectionSnapshot } from "../data/types";
import { buildSystemHealthSummary } from "../state/triage";
import {
  makeManifest,
  makeSampleMonteCarloModelsPayload,
  makeSectionSnapshot,
  MODELS_RUN_COMPLETED_UTC,
} from "../testing/fixtures";
import { buildForecastViewModel } from "../components/forecast/forecastDataWiring";
import { ForecastPage } from "./ForecastPage";
import type { ViewPageProps } from "./pageProps";

const PAGES_DIR = dirname(fileURLToPath(import.meta.url));
const FORECAST_CSS = readFileSync(join(PAGES_DIR, "../components/forecast/forecast.css"), "utf8");
const BASE_UTC = MODELS_RUN_COMPLETED_UTC;

function makeWin(windowKey: "1h" | "24h" | "30d", covPct: number, wqlPct: number, exc: number, slots: number) {
  return {
    windowKey,
    windowSeconds: windowKey === "1h" ? 3600 : windowKey === "24h" ? 86400 : 30 * 86400,
    startUtc: BASE_UTC - 86400,
    endUtc: BASE_UTC,
    totalSlots: slots,
    scoredSlots: slots,
    evaluatedSlots: slots,
    abstainedSlots: 0,
    missingActualSlots: 0,
    coveredSlots: slots - exc,
    exceedanceCount: exc,
    coveragePct: covPct,
    abstentionRatePct: 0,
    meanPinballKw: 0.35,
    normalizedPinballPct: wqlPct,
    meanExcessKw: 12,
    meanExcessPct: 1.2,
    maxShortfallKw: exc > 0 ? 18 : 0,
    meanActualKw: 1000,
  };
}

function makeSeries(
  seriesId: string,
  shortLabel: string,
  label: string,
  meanAbsKw: number,
  exc30d: number,
): ActiveModelSeriesPayload {
  return {
    seriesId,
    source: seriesId.split(":")[0],
    level: "total",
    key: null,
    label,
    shortLabel,
    latestActualUtc: BASE_UTC,
    referenceMeanActualKw: meanAbsKw,
    referenceMeanAbsActualKw: meanAbsKw,
    bucketSeconds: 3600,
    windows: {
      "1h": makeWin("1h", 100, 0.03, 0, 12),
      "24h": makeWin("24h", 99.65, 0.04, 1, 288),
      "30d": makeWin("30d", 99.92, 0.038, exc30d, 8640),
    },
    detail24h: [
      { tsUtc: BASE_UTC - 3600, actualKw: meanAbsKw * 0.92, forecastKw: meanAbsKw, forecasterId: "margin_v2", isExceedance: false },
      { tsUtc: BASE_UTC - 1800, actualKw: meanAbsKw * 1.03, forecastKw: meanAbsKw, forecasterId: "margin_v2", isExceedance: true },
    ],
    hourly30d: [
      {
        bucketStartUtc: BASE_UTC - 86400,
        actualMinKw: meanAbsKw * 0.8,
        actualMeanKw: meanAbsKw * 0.9,
        actualMaxKw: meanAbsKw * 0.96,
        forecastAtMaxActualKw: meanAbsKw,
        forecastMeanKw: meanAbsKw * 0.99,
        forecasterId: "margin_v2",
        exceedanceCount: 0,
        abstainedCount: 0,
        slotCount: 12,
      },
      {
        bucketStartUtc: BASE_UTC - 43200,
        actualMinKw: meanAbsKw * 0.85,
        actualMeanKw: meanAbsKw * 0.95,
        actualMaxKw: meanAbsKw * 1.02,
        forecastAtMaxActualKw: meanAbsKw,
        forecastMeanKw: meanAbsKw,
        forecasterId: "margin_v2",
        exceedanceCount: 1,
        abstainedCount: 0,
        slotCount: 12,
      },
    ],
    exceedances30d: [],
    totalExceedances30d: exc30d,
    exceedancesTruncated: false,
  };
}

function makeRichActivePayload(includeHeadroom30d = true): ActiveModelPayload {
  const s1 = makeSeries("heatpump:fleet_total", "HP", "Heatpump Fleet Total", 850, 2);
  const s2 = makeSeries("nz_emi:total:NZ", "NZ", "New Zealand Grid", 4_500_000, 4);
  const s3 = makeSeries("ercot:total", "ERCOT", "ERCOT Total", 42_000, 1);
  return {
    schemaVersion: 1,
    timezone: "America/Los_Angeles",
    horizonSeconds: 3600,
    horizonSlug: "1h",
    targetQuantile: 0.999,
    windowDays: 30,
    asOfUtc: BASE_UTC,
    objective: {
      name: "pinball_q999",
      quantile: 0.999,
      shortfallWeight: 0.999,
      excessWeight: 0.001,
      ratioLabel: "999:1",
      unit: "kW",
      lowerIsBetter: true,
    },
    activeForecaster: {
      forecasterId: "margin_v2",
      modelName: "quantile_margin",
      modelVersion: "2.0.0",
      effectiveFromUtc: BASE_UTC - 86400,
      effectiveFromPacific: "2026-12-10T12:00:00-08:00",
      recordedAtUtc: BASE_UTC - 86400,
      artifactId: "nightly-margin_v2-20261211",
      reason: "Weekly auto-promotion",
    },
    timeline: [
      {
        forecasterId: "margin_v2",
        modelName: "quantile_margin",
        modelVersion: "2.0.0",
        effectiveFromUtc: BASE_UTC - 86400,
        effectiveFromPacific: "2026-12-10T12:00:00-08:00",
        recordedAtUtc: BASE_UTC - 86400,
        artifactId: "nightly-margin_v2-20261211",
        reason: "Weekly auto-promotion",
      },
    ],
    blendedWindows: {
      "1h": { windowKey: "1h", seriesCount: 3, coveragePct: 100, normalizedPinballPct: 0.03, meanPinballKw: 0.3, abstentionRatePct: 0, exceedanceCount: 0, evaluatedSlots: 36, scoredSlots: 36, maxShortfallKw: 0 },
      "24h": { windowKey: "24h", seriesCount: 3, coveragePct: 99.65, normalizedPinballPct: 0.04, meanPinballKw: 0.4, abstentionRatePct: 0, exceedanceCount: 3, evaluatedSlots: 864, scoredSlots: 864, maxShortfallKw: 15 },
      "30d": { windowKey: "30d", seriesCount: 3, coveragePct: 99.97, normalizedPinballPct: 0.038, meanPinballKw: 0.35, abstentionRatePct: 0.1, exceedanceCount: 7, evaluatedSlots: 25920, scoredSlots: 25920, maxShortfallKw: 18 },
    },
    horizons: [
      {
        slug: "1h", horizonSeconds: 3600, label: "1h", sectionId: "active_model", dataPath: "data/sections/active_model.json",
        status: "ok", generatedAt: "2026-12-11T20:00:00Z", summary: "ok", activeForecasterId: "margin_v2",
        coverage30dPct: 99.97, normalizedPinball30dPct: 0.038, exceedances30d: 7, evaluatedSlots30d: 25920, scoredSlots30d: 25920,
        headroomSpark30d: [-4.2, -3.1, -1.8, 0.4, -2.5],
      },
      {
        slug: "1w", horizonSeconds: 604800, label: "1w", sectionId: "active_model_1w", dataPath: "data/sections/active_model_1w.json",
        status: "ok", generatedAt: "2026-12-11T20:00:00Z", summary: "ok", activeForecasterId: "margin_weekly",
        coverage30dPct: 99.84, normalizedPinball30dPct: 0.062, exceedances30d: 14,
        headroomSpark30d: [-3.5, -1.0, 1.2],
      },
      {
        slug: "1m", horizonSeconds: 2592000, label: "1m", sectionId: "active_model_1m", dataPath: "data/sections/active_model_1m.json",
        status: "pending", generatedAt: "2026-12-11T20:00:00Z", summary: "awaiting", activeForecasterId: null,
        coverage30dPct: null, normalizedPinball30dPct: null, exceedances30d: null,
      },
    ],
    ...(includeHeadroom30d
      ? {
        headroom30d: [
          { bucketStartUtc: BASE_UTC - 86400, minMarginPct: -8.0, medianMarginPct: -4.0, maxMarginPct: -1.5, exceedanceCount: 0, seriesCount: 3 },
          { bucketStartUtc: BASE_UTC - 43200, minMarginPct: -6.0, medianMarginPct: -2.0, maxMarginPct: 2.0, exceedanceCount: 1, seriesCount: 3 },
        ],
      }
      : {}),
    series: [s1, s2, s3],
  };
}

function makeProps(
  query: Readonly<Record<string, string>> = {},
  sectionsOverride?: Readonly<Record<string, SectionSnapshot>>,
): ViewPageProps {
  const manifest = makeManifest();
  const activePayload = makeRichActivePayload(true);
  const modelsPayload = makeSampleMonteCarloModelsPayload({
    skippedModels: [
      { modelAlias: "short_horizon_only", modelName: "ar_fast", modelKind: "direct", horizonSeconds: 3600, reason: "max horizon 1h" },
    ],
  });
  const sections: Readonly<Record<string, SectionSnapshot>> = sectionsOverride ?? {
    active_model: makeSectionSnapshot({
      sectionId: "active_model",
      category: "forecasting",
      payload: activePayload as unknown as Readonly<Record<string, unknown>>,
    }),
    models: makeSectionSnapshot({
      sectionId: "models",
      category: "forecasting",
      payload: modelsPayload as unknown as Readonly<Record<string, unknown>>,
    }),
  };
  const nowMs = Date.parse("2026-12-11T20:15:00Z");
  return {
    manifest,
    sections,
    traces: {},
    health: buildSystemHealthSummary(manifest, sections, nowMs),
    query,
    nowMs,
    timeZone: "UTC",
    onNavigate: () => {},
    onQueryChange: () => {},
    onLoadCompanion: () => {},
    onLoadTrace: () => {},
    onScrubLockChange: () => {},
  };
}

describe("ForecastPage production view", () => {
  it("enforces zero hardcoded color literals in forecast.css", () => {
    expect(FORECAST_CSS).not.toMatch(/#[0-9a-fA-F]{3,8}\b/);
    expect(FORECAST_CSS).not.toMatch(/\brgba?\(/i);
    expect(FORECAST_CSS).not.toMatch(/\/\*|\/\//);
  });

  it("renders 3-horizon deck, blended headroom mode, leaderboard with coupled metrics, compare, dossier, and tier-3 details", () => {
    const html = renderToStaticMarkup(<ForecastPage {...makeProps()} />);

    expect(html).toContain('data-view-page="forecast"');
    expect(html).toContain('data-horizon-card="1h"');
    expect(html).toContain('data-horizon-card="1w"');
    expect(html).toContain('data-horizon-card="1m"');
    expect(html).toContain("7b / 25,920");
    expect(html).toContain("14 breaches");
    expect(html).toContain('data-chart-mode="blended"');
    expect(html).toContain('data-blended-wql-line="1"');
    expect(html).toContain('data-blended-wql-area="1"');
    expect(html).toContain('data-breach-bars="1"');
    expect(html).toContain("SIMULTANEOUS SERIES BREACHING q99.9");
    expect(html).not.toContain('data-persistence-baseline="1"');
    expect(html).not.toContain('data-skill-gain-fill="1"');
    expect(html).not.toContain("Persistence Baseline");
    expect(html).not.toContain("vs pers.");
    expect(html).toContain("Equal-weighted suite");
    expect(html).toContain('data-suite-scope-bar="1"');
    expect(html).toContain("Suite: 3/3 scored");
    expect(html).not.toContain('data-multi-picker="1"');
    expect(html).toContain('data-suite-kpis="1"');
    expect(html).toContain('data-forecast-leaderboard="1"');
    expect(html).toContain('data-phone-compare-banner="1"');
    expect(html).toContain("Open Graph");
    expect(html).toContain('data-model-compare="1"');
    expect(html).toContain('data-model-dossier="margin_v2"');
    expect(html).toContain("Set as Compare A");
    expect(html).toContain("Set as Compare B");
    expect(html).toContain("Inspect Data SLAs");
    expect(html).toContain('data-tier3-details="1"');
    expect(html).toContain("Monte Carlo Stress-Test Summary");
    expect(html).toContain("Active Forecaster Schedule Timeline");
    expect(html).toContain("Skipped / Incompatible Models");
    expect(html).toContain("Recent Backtest Runs");
    expect(html).not.toContain("gs://");

    const modelThIdx = html.indexOf('<th class="col-pin">Model</th>');
    const wqlThIdx = html.indexOf("wQL %");
    const covThIdx = html.indexOf("Coverage (b/N)");
    expect(modelThIdx).toBeGreaterThan(-1);
    expect(wqlThIdx).toBeGreaterThan(modelThIdx);
    expect(covThIdx).toBeGreaterThan(wqlThIdx);
  });

  it("renders Multi-Series margin overlay with native GW/MW/kW formatting and Single mode with synced pinball loss", () => {
    const multiHtml = renderToStaticMarkup(
      <ForecastPage {...makeProps({ mode: "multi", series: "heatpump:fleet_total,nz_emi:total:NZ,ercot:total" })} />,
    );
    expect(multiHtml).toContain('data-chart-mode="multi"');
    expect(multiHtml).toContain('data-multi-readout="1"');
    expect(multiHtml).toContain('data-contrib-strip="1"');
    expect(multiHtml).toContain("GW");
    expect(multiHtml).toContain("MW");
    expect(multiHtml).not.toContain("4.5M kW");

    const singleHtml = renderToStaticMarkup(
      <ForecastPage {...makeProps({ mode: "single", single: "heatpump:fleet_total", win: "24h" })} />,
    );
    expect(singleHtml).toContain('data-chart-mode="single"');
    expect(singleHtml).toContain('data-single-readout="1"');
    expect(singleHtml).toContain('data-pinball-subchart="1"');
    expect(singleHtml).toContain("Synced Pinball Loss");
    expect(singleHtml).not.toContain("+Persistence");
    expect(singleHtml).not.toContain("Pers ");
  });

  it("renders explicit loading and error states cleanly when snapshots are missing or invalid", () => {
    const emptyHtml = renderToStaticMarkup(<ForecastPage {...makeProps({}, {})} />);
    expect(emptyHtml).toContain('data-view-page="forecast"');
    expect(emptyHtml).toContain('data-section-state="loading"');

    const badSections: Record<string, SectionSnapshot> = {
      active_model: makeSectionSnapshot({ sectionId: "active_model", payload: { broken: true } }),
      models: makeSectionSnapshot({ sectionId: "models", payload: { broken: true } }),
    };
    const errHtml = renderToStaticMarkup(<ForecastPage {...makeProps({}, badSections)} />);
    expect(errHtml).toContain('data-view-page="forecast"');
    expect(errHtml).toContain('data-section-state="error"');
  });

  it("hydrates horizon deck sparklines from companion headroom30d and hourly30d when headroomSpark30d is empty", () => {
    const base = makeRichActivePayload(true);
    const parentNoSparks: ActiveModelPayload = {
      ...base,
      horizons: base.horizons!.map((h) => ({ ...h, status: "ok" as const, headroomSpark30d: [] })),
    };
    const comp1w = makeRichActivePayload(true);
    const comp1m = makeRichActivePayload(false);
    const sections: Record<string, SectionSnapshot> = {
      active_model: makeSectionSnapshot({ sectionId: "active_model", category: "forecasting", payload: parentNoSparks as unknown as Readonly<Record<string, unknown>> }),
      active_model_1w: makeSectionSnapshot({ sectionId: "active_model_1w", category: "forecasting", payload: comp1w as unknown as Readonly<Record<string, unknown>> }),
      active_model_1m: makeSectionSnapshot({ sectionId: "active_model_1m", category: "forecasting", payload: comp1m as unknown as Readonly<Record<string, unknown>> }),
      models: makeSectionSnapshot({ sectionId: "models", category: "forecasting", payload: makeSampleMonteCarloModelsPayload() as unknown as Readonly<Record<string, unknown>> }),
    };
    const html = renderToStaticMarkup(<ForecastPage {...makeProps({}, sections)} />);
    expect(html).not.toContain("Awaiting headroom series");
    expect(html).toContain('class="forecast-sticky-bar fc-phone-only"');
    expect(html).toContain('class="is-clickable');
    expect(html).toContain("Suite GeoMean wQL · 30d");
    expect(html).not.toContain("Headroom Margin (Actual");
  });

  it("renders abstention-aware coverage/breach pairing without persistence delta wording", () => {
    const base = makeRichActivePayload(true);
    const warmupSeries: ActiveModelSeriesPayload = {
      ...base.series[0],
      seriesId: "nz_emi:king_country",
      shortLabel: "NZ:KC",
      windows: {
        ...base.series[0].windows,
        "30d": { ...base.series[0].windows["30d"], scoredSlots: 7958, evaluatedSlots: 74, abstainedSlots: 7884, exceedanceCount: 4, coveragePct: 0.88, normalizedPinballPct: 0.9 },
      },
    };
    const activeWithAbst: ActiveModelPayload = {
      ...base,
      series: [warmupSeries, base.series[1], base.series[2]],
      blendedWindows: {
        ...base.blendedWindows!,
        "30d": { ...base.blendedWindows!["30d"], coveragePct: 20.89, normalizedPinballPct: 0.9, exceedanceCount: 7634, scoredSlots: 72544, evaluatedSlots: 15155 },
      },
      horizons: [{ ...base.horizons![0], coverage30dPct: 20.89, exceedances30d: 7634, scoredSlots30d: 72544, evaluatedSlots30d: 15155 }, base.horizons![1], base.horizons![2]],
    };
    const sections: Record<string, SectionSnapshot> = {
      active_model: makeSectionSnapshot({ sectionId: "active_model", category: "forecasting", payload: activeWithAbst as unknown as Readonly<Record<string, unknown>> }),
      models: makeSectionSnapshot({ sectionId: "models", category: "forecasting", payload: makeSampleMonteCarloModelsPayload() as unknown as Readonly<Record<string, unknown>> }),
    };
    const html = renderToStaticMarkup(<ForecastPage {...makeProps({}, sections)} />);
    expect(html).toContain("4b · 7,884 abst / 7,958");
    expect(html).toContain("7,634b · 57,389 abst / 72,544");
    expect(html).toContain("4b / 8,640");
    expect(html).not.toContain("vs pers.");
    expect(html).toContain("Equal-weighted suite");
  });

  it("requests 1 fallback trace shard per non-active horizon when headroomSpark30d and headroom30d are empty, and 0 when present", () => {
    const base = makeRichActivePayload(false);
    const slimSeries = (prefix: string) => base.series.map((s, idx) => ({
      ...s, detail24h: [], hourly30d: [], tracePath: `data/traces/${prefix}_s${idx}.json`,
    }));
    const comp1w: ActiveModelPayload = { ...base, horizonSlug: "1w", horizonSeconds: 604800, series: slimSeries("1w") };
    const comp1m: ActiveModelPayload = { ...base, horizonSlug: "1m", horizonSeconds: 2592000, series: slimSeries("1m") };
    const parentNoSparks: ActiveModelPayload = { ...base, horizons: base.horizons!.map((h) => ({ ...h, status: "ok" as const, headroomSpark30d: [] })) };
    const mkSnap = (id: string, payload: unknown) => makeSectionSnapshot({ sectionId: id, category: "forecasting", payload: payload as Readonly<Record<string, unknown>> });
    const sectionsEmpty = { active_model: mkSnap("active_model", parentNoSparks), active_model_1w: mkSnap("active_model_1w", comp1w), active_model_1m: mkSnap("active_model_1m", comp1m) };

    const vmBefore = buildForecastViewModel(sectionsEmpty, {}, {}, "normalizedPinballPct", "asc");
    expect(vmBefore.pendingSparkTraces).toEqual(["data/traces/1w_s0.json", "data/traces/1m_s0.json"]);

    const shard = { seriesId: base.series[0].seriesId, bucketSeconds: 3600, detail24h: [], hourly30d: base.series[0].hourly30d, exceedances30d: [], totalExceedances30d: 0, exceedancesTruncated: false };
    const loadedTraces = { "data/traces/1w_s0.json": shard, "data/traces/1m_s0.json": shard };
    const vmAfter = buildForecastViewModel(sectionsEmpty, loadedTraces, {}, "normalizedPinballPct", "asc");
    expect(vmAfter.pendingSparkTraces).toEqual([]);
    expect(vmAfter.cards.every((c) => c.headroomSpark.length >= 2)).toBe(true);

    const parentWithSparks: ActiveModelPayload = { ...base, horizons: base.horizons!.map((h) => ({ ...h, status: "ok" as const, headroomSpark30d: [-3.2, -1.1, 0.4] })) };
    const sectionsPresent = { ...sectionsEmpty, active_model: mkSnap("active_model", parentWithSparks) };
    const vmPresent = buildForecastViewModel(sectionsPresent, {}, {}, "normalizedPinballPct", "asc");
    expect(vmPresent.pendingSparkTraces).toEqual([]);
  });

  it("includes all scored series in Blended mode, hydrates all scored traces, lifts Multi-Series 5-cap, and labels warming series", () => {
    const base = makeRichActivePayload(true);
    const extraScored = Array.from({ length: 4 }, (_, i) => ({
      ...makeSeries(`region:s${i}`, `R${i}`, `Region ${i}`, 12_000 + i * 1000, i % 2),
      tracePath: `data/traces/scored_${i}.json`,
    }));
    const warmingSeries: ActiveModelSeriesPayload[] = Array.from({ length: 2 }, (_, i) => ({
      ...makeSeries(`warm:w${i}`, `W${i}`, `Warming ${i}`, 5000, 0),
      windows: {
        "1h": makeWin("1h", 0, 0, 0, 0),
        "24h": makeWin("24h", 0, 0, 0, 0),
        "30d": makeWin("30d", 0, 0, 0, 0),
      },
      detail24h: [],
      hourly30d: [],
      tracePath: `data/traces/warm_${i}.json`,
    }));
    const nineSeriesPayload: ActiveModelPayload = {
      ...base,
      series: [
        ...base.series.map((s, idx) => ({ ...s, tracePath: `data/traces/base_${idx}.json` })),
        ...extraScored,
        ...warmingSeries,
      ],
    };
    const baseModels = makeSampleMonteCarloModelsPayload();
    const fastWeak = { ...baseModels.leaderboard[0], modelAlias: "fast_weak", modelName: "fast_weak", normalizedPinballPct: 0.4, pinballSkillScore: 0.99, fitSeconds: 0.01, predictSeconds: 0.01 };
    const strongB = { ...baseModels.leaderboard[0], modelAlias: "runner_up", modelName: "runner_up", normalizedPinballPct: 0.035, pinballSkillScore: 0.35, fitSeconds: 9, predictSeconds: 1 };
    const sections: Record<string, SectionSnapshot> = {
      active_model: makeSectionSnapshot({ sectionId: "active_model", category: "forecasting", payload: nineSeriesPayload as unknown as Readonly<Record<string, unknown>> }),
      models: makeSectionSnapshot({ sectionId: "models", category: "forecasting", payload: { ...baseModels, leaderboard: [...baseModels.leaderboard, fastWeak, strongB] } as unknown as Readonly<Record<string, unknown>> }),
    };

    const vmBlended = buildForecastViewModel(sections, {}, { mode: "blended" }, "normalizedPinballPct", "asc");
    expect(vmBlended.pendingActiveTraces).toHaveLength(7);
    expect(vmBlended.pendingActiveTraces).not.toContain("data/traces/warm_0.json");
    expect(vmBlended.pendingActiveTraces).not.toContain("data/traces/warm_1.json");

    const blendedHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "blended", series: "heatpump:fleet_total,nz_emi:total:NZ" }, sections)} />);
    expect(blendedHtml).toContain("Suite: 7/9 scored");
    expect(blendedHtml).toContain("2 warming up");
    expect(blendedHtml).toContain("7 / 7");
    expect(blendedHtml).toContain("(warming)");

    const allSevenIds = nineSeriesPayload.series.slice(0, 7).map((s) => s.seriesId).join(",");
    const multiAllHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "multi", series: allSevenIds }, sections)} />);
    expect(multiAllHtml).toContain('data-multi-picker="1"');
    expect(multiAllHtml).toContain("Series (7/7 scored)");
    expect(multiAllHtml).toContain("Awaiting matured forecasts for this horizon");
    expect(multiAllHtml).not.toContain("Select all");

    const multiDefaultHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "multi" }, sections)} />);
    expect(multiDefaultHtml).toContain("Series (5/7 scored)");
    expect(multiDefaultHtml).toContain("Select all");

    const vmTime = buildForecastViewModel(sections, {}, {}, "runtimeSeconds", "asc");
    const vmSkill = buildForecastViewModel(sections, {}, {}, "pinballSkillScore", "desc");
    expect(vmTime.rows[0].modelAlias).toBe("fast_weak");
    expect(vmSkill.rows[0].modelAlias).toBe("fast_weak");
    expect([vmBlended.compareA, vmBlended.compareB]).toEqual(["margin_v2", "runner_up"]);
    expect([vmTime.compareA, vmTime.compareB]).toEqual(["margin_v2", "runner_up"]);
    expect([vmSkill.compareA, vmSkill.compareB]).toEqual(["margin_v2", "runner_up"]);
  });
});

function makeSwitchSections(): Record<string, SectionSnapshot> {
  const base = makeRichActivePayload(true);
  const withSwitches: ActiveModelPayload = {
    ...base,
    timeline: [
      { ...base.timeline[0], forecasterId: "margin_v1", effectiveFromUtc: BASE_UTC - 200_000 },
      { ...base.timeline[0], forecasterId: "out_of_range_early", effectiveFromUtc: BASE_UTC - 150_000 },
      { ...base.timeline[0], forecasterId: "margin_v2", effectiveFromUtc: BASE_UTC - 78_000 - base.horizonSeconds },
      { ...base.timeline[0], forecasterId: "out_of_range_late", effectiveFromUtc: BASE_UTC + 10_000 },
    ],
  };
  return {
    active_model: makeSectionSnapshot({ sectionId: "active_model", category: "forecasting", payload: withSwitches as unknown as Readonly<Record<string, unknown>> }),
    models: makeSectionSnapshot({ sectionId: "models", category: "forecasting", payload: makeSampleMonteCarloModelsPayload() as unknown as Readonly<Record<string, unknown>> }),
  };
}

describe("ForecastPage model switch markers", () => {
  it("renders switch markers and Model in effect legend in Blended and Multi-Series modes only when in range", () => {
    const sections = makeSwitchSections();
    const blendedHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "blended", win: "30d" }, sections)} />);
    expect(blendedHtml).toContain('data-switch-marker="margin_v2"');
    expect(blendedHtml).not.toContain('data-switch-marker="margin_v1"');
    expect(blendedHtml).not.toContain('data-switch-marker="out_of_range_early"');
    expect(blendedHtml).not.toContain('data-switch-marker="out_of_range_late"');
    expect(blendedHtml).toContain("Model in effect");

    const multiHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "multi", win: "30d", series: "heatpump:fleet_total,nz_emi:total:NZ" }, sections)} />);
    expect(multiHtml).toContain('data-switch-marker="margin_v2"');
    expect(multiHtml).not.toContain('data-switch-marker="out_of_range_early"');
    expect(multiHtml).toContain("Model in effect");

    const blendedNone = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "blended", win: "30d" })} />);
    expect(blendedNone).not.toContain("data-switch-marker=");
    expect(blendedNone).not.toContain("Model in effect");

    const multiNone = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "multi", win: "30d", series: "heatpump:fleet_total,nz_emi:total:NZ" })} />);
    expect(multiNone).not.toContain("data-switch-marker=");
    expect(multiNone).not.toContain("Model in effect");
  });

  it("renders switch markers with labels on Single load chart and without duplicate text labels on synced Pinball Loss", () => {
    const singleHtml = renderToStaticMarkup(
      <ForecastPage {...makeProps({ mode: "single", win: "30d", single: "heatpump:fleet_total" }, makeSwitchSections())} />,
    );
    expect(singleHtml).toContain("Model in effect");
    expect((singleHtml.match(/data-switch-marker="margin_v2"/g) ?? []).length).toBe(2);
    const pinballStart = singleHtml.indexOf('data-pinball-subchart="1"');
    const pinballSvg = singleHtml.slice(pinballStart, singleHtml.indexOf("</svg>", pinballStart) + 6);
    expect(singleHtml.slice(0, pinballStart)).toContain(">margin_v2</text>");
    expect(pinballSvg).toContain('data-switch-marker="margin_v2"');
    expect(pinballSvg).not.toContain(">margin_v2</text>");

    const singleNone = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "single", win: "30d", single: "heatpump:fleet_total" })} />);
    expect(singleNone).not.toContain("data-switch-marker=");
    expect(singleNone).not.toContain("Model in effect");
  });

  it("renders calm exceedance encodings without per-point breach circles across sparklines, Blended, Multi, and Single charts", () => {
    const blendedHtml = renderToStaticMarkup(<ForecastPage {...makeProps({ mode: "blended", win: "30d" })} />);
    const sparkStart = blendedHtml.indexOf('class="fc-spark-svg"');
    const sparkSvg = blendedHtml.slice(sparkStart, blendedHtml.indexOf("</svg>", sparkStart) + 6);
    expect(sparkSvg).toContain('data-breach-fill="1"');
    expect(sparkSvg).not.toContain("<circle");

    const envStart = blendedHtml.indexOf('data-chart-mode="blended"');
    const envSvg = blendedHtml.slice(envStart, blendedHtml.indexOf("</svg>", envStart) + 6);
    expect(envSvg).toContain('data-blended-wql-line="1"');
    expect(envSvg).toContain('data-breach-bars="1"');
    expect((envSvg.match(/<circle\b/g) ?? []).length).toBe(1);
    expect(blendedHtml).toContain('class="fc-legend-bar"');
    expect(blendedHtml).toContain("Isolated (1)");
    expect(blendedHtml).toContain("Systemic (2+)");

    const multiHtml = renderToStaticMarkup(
      <ForecastPage {...makeProps({ mode: "multi", win: "24h", series: "heatpump:fleet_total,nz_emi:total:NZ" })} />,
    );
    const multiStart = multiHtml.indexOf('data-chart-mode="multi"');
    const multiSvg = multiHtml.slice(multiStart, multiHtml.indexOf("</svg>", multiStart) + 6);
    expect(multiSvg).toContain('data-breach-rug="1"');
    expect((multiSvg.match(/<circle\b/g) ?? []).length).toBe(2);

    const singleHtml = renderToStaticMarkup(
      <ForecastPage {...makeProps({ mode: "single", win: "24h", single: "heatpump:fleet_total" })} />,
    );
    const singleStart = singleHtml.indexOf('data-chart-mode="single"');
    const singleSvg = singleHtml.slice(singleStart, singleHtml.indexOf("</svg>", singleStart) + 6);
    expect(singleSvg).toContain('data-breach-ribbon="1"');
    expect(singleSvg).toContain('data-breach-rug="1"');
    expect((singleSvg.match(/<circle\b/g) ?? []).length).toBe(2);
    expect(singleHtml).toContain("Exceedance (Actual &gt; q99.9)");
  });
});
