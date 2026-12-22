import type {
  ActiveModelHeadroomPoint,
  ActiveModelHourlyBucket,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ActiveModelWindowKey,
} from "../../data/types";
import { seriesColorForIndex } from "../modelsTraceModel";
import { computeSlotPinball } from "../pinballDiagnostics";
import { inferAbstainedSlots, pickPowerScale, type PowerScale } from "./formatters";

export type ForecastWindow = "24h" | "30d";

export interface SeriesMarginSample {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly tsUtc: number;
  readonly marginPct: number;
  readonly actualKw: number;
  readonly forecastKw: number;
  readonly exceedanceCount: number;
}

export interface BlendedEnvelopeBucket {
  readonly tsUtc: number;
  readonly minMarginPct: number;
  readonly p25MarginPct: number;
  readonly medianMarginPct: number;
  readonly p75MarginPct: number;
  readonly maxMarginPct: number;
  readonly exceedanceCount: number;
  readonly seriesCount: number;
  readonly tightestLabel: string | null;
  readonly tightestActualKw: number | null;
  readonly tightestForecastKw: number | null;
  readonly breachingLabels: readonly string[];
}

export interface SeriesContribution {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly label: string;
  readonly color: string;
  readonly peakLoadKw: number | null;
  readonly wqlPct: number | null;
  readonly coveragePct: number | null;
  readonly breaches: number;
  readonly slots: number;
  readonly abstainedSlots: number;
}

export interface SuiteKpiSummary {
  readonly geoMeanWqlPct: number | null;
  readonly deltaVsPersistencePct: number | null;
  readonly pooledCoveragePct: number | null;
  readonly totalBreaches: number;
  readonly totalSlots: number;
  readonly totalAbstainedSlots: number;
  readonly worstSeries: SeriesContribution | null;
  readonly tightestMarginPct: number | null;
  readonly tightestSeriesLabel: string | null;
}

export interface MultiSeriesSlotValue {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly color: string;
  readonly marginPct: number | null;
  readonly actualKw: number | null;
  readonly forecastKw: number | null;
  readonly isBreach: boolean;
}

export interface MultiSeriesTimeline {
  readonly timestamps: readonly number[];
  readonly seriesMeta: readonly { readonly seriesId: string; readonly shortLabel: string; readonly color: string; readonly dash: string }[];
  readonly slots: readonly (readonly MultiSeriesSlotValue[])[];
  readonly contributions: readonly SeriesContribution[];
  readonly minMarginPct: number;
  readonly maxMarginPct: number;
}

export interface SingleSeriesPoint {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly actualMinKw: number | null;
  readonly forecastKw: number | null;
  readonly persistenceKw: number | null;
  readonly isBreach: boolean;
  readonly exceedanceCount: number;
  readonly pinballKw: number | null;
  readonly shortfallKw: number;
  readonly excessKw: number;
}

export interface SingleSeriesModel {
  readonly points: readonly SingleSeriesPoint[];
  readonly outlookPoints: readonly { readonly tsUtc: number; readonly forecastKw: number }[];
  readonly scale: PowerScale;
  readonly hasDetail24h: boolean;
}

const MULTI_DASHES: readonly string[] = ["", "6 3", "2 2", "8 3 2 3", "4 2"];
const WINDOW_SECS: Readonly<Record<ForecastWindow, number>> = { "24h": 86_400, "30d": 30 * 86_400 };
const MAX_ENVELOPE_BUCKETS = 60;

export function resolveSeriesScale(series: ActiveModelSeriesPayload): number | null {
  if (series.referenceMeanAbsActualKw != null && Number.isFinite(series.referenceMeanAbsActualKw) && series.referenceMeanAbsActualKw > 0) {
    return series.referenceMeanAbsActualKw;
  }
  if (series.referenceMeanActualKw != null && Number.isFinite(series.referenceMeanActualKw) && Math.abs(series.referenceMeanActualKw) > 0) {
    return Math.abs(series.referenceMeanActualKw);
  }
  return meanAbsFromPoints(series);
}

export function isSeriesScored(s: ActiveModelSeriesPayload, win: ForecastWindow): boolean {
  const w = s.windows[win];
  return w.scoredSlots > 0 || w.evaluatedSlots > 0 || s.hourly30d.length > 0 || s.detail24h.length > 0;
}

function meanAbsFromPoints(series: ActiveModelSeriesPayload): number | null {
  let sum = 0;
  let count = 0;
  for (const b of series.hourly30d) {
    const val = b.actualMeanKw ?? b.actualMaxKw;
    if (val !== null && Number.isFinite(val)) { sum += Math.abs(val); count += 1; }
  }
  if (count === 0) {
    for (const p of series.detail24h) {
      if (p.actualKw !== null && Number.isFinite(p.actualKw)) { sum += Math.abs(p.actualKw); count += 1; }
    }
  }
  return count > 0 && sum / count > 0 ? sum / count : null;
}

export function computeMarginPct(
  actualKw: number | null,
  forecastKw: number | null,
  scale: number | null,
): number | null {
  if (actualKw === null || forecastKw === null || scale === null) return null;
  if (!Number.isFinite(actualKw) || !Number.isFinite(forecastKw) || !Number.isFinite(scale) || scale <= 0) return null;
  return ((actualKw - forecastKw) / scale) * 100;
}

function quantileSorted(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const idx = q * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function mergeWorstSample(target: Map<number, SeriesMarginSample>, key: number, next: SeriesMarginSample): void {
  const prev = target.get(key);
  if (!prev) { target.set(key, next); return; }
  const combinedExc = prev.exceedanceCount + next.exceedanceCount;
  target.set(key, next.marginPct > prev.marginPct ? { ...next, exceedanceCount: combinedExc } : { ...prev, exceedanceCount: combinedExc });
}

function collectDetailSamples(
  series: ActiveModelSeriesPayload,
  scale: number,
  startUtc: number,
  asOfUtc: number,
  bucketSpanSec: number,
): Map<number, SeriesMarginSample> {
  const byBucket = new Map<number, SeriesMarginSample>();
  for (const p of series.detail24h) {
    if (p.tsUtc < startUtc || p.tsUtc > asOfUtc) continue;
    const m = computeMarginPct(p.actualKw, p.forecastKw, scale);
    if (m === null) continue;
    const bTs = Math.floor(p.tsUtc / bucketSpanSec) * bucketSpanSec;
    mergeWorstSample(byBucket, bTs, {
      seriesId: series.seriesId, shortLabel: series.shortLabel, tsUtc: bTs,
      marginPct: m, actualKw: p.actualKw!, forecastKw: p.forecastKw!, exceedanceCount: p.isExceedance ? 1 : 0,
    });
  }
  return byBucket;
}

function collectHourlySamples(
  series: ActiveModelSeriesPayload,
  scale: number,
  startUtc: number,
  asOfUtc: number,
  bucketSpanSec: number,
): Map<number, SeriesMarginSample> {
  const byBucket = new Map<number, SeriesMarginSample>();
  const step = series.bucketSeconds ?? 3600;
  for (const b of series.hourly30d) {
    if (b.bucketStartUtc + step < startUtc || b.bucketStartUtc > asOfUtc) continue;
    const m = computeMarginPct(b.actualMaxKw, b.forecastAtMaxActualKw, scale);
    if (m === null) continue;
    const bTs = Math.floor(b.bucketStartUtc / bucketSpanSec) * bucketSpanSec;
    mergeWorstSample(byBucket, bTs, {
      seriesId: series.seriesId, shortLabel: series.shortLabel, tsUtc: bTs,
      marginPct: m, actualKw: b.actualMaxKw!, forecastKw: b.forecastAtMaxActualKw!, exceedanceCount: b.exceedanceCount,
    });
  }
  return byBucket;
}

function extractSeriesSamples(
  series: ActiveModelSeriesPayload,
  win: ForecastWindow,
  asOfUtc: number,
  bucketSpanSec: number,
): readonly SeriesMarginSample[] {
  const scale = resolveSeriesScale(series);
  if (scale === null) return [];
  const startUtc = asOfUtc - WINDOW_SECS[win];
  const byBucket = win === "24h" && series.detail24h.length > 0
    ? collectDetailSamples(series, scale, startUtc, asOfUtc, bucketSpanSec)
    : collectHourlySamples(series, scale, startUtc, asOfUtc, bucketSpanSec);
  return [...byBucket.values()].sort((a, b) => a.tsUtc - b.tsUtc);
}

function fromHeadroom30d(points: readonly ActiveModelHeadroomPoint[]): readonly BlendedEnvelopeBucket[] {
  return points.map((p) => ({
    tsUtc: p.bucketStartUtc, minMarginPct: p.minMarginPct,
    p25MarginPct: (p.minMarginPct + p.medianMarginPct) / 2, medianMarginPct: p.medianMarginPct,
    p75MarginPct: (p.medianMarginPct + p.maxMarginPct) / 2, maxMarginPct: p.maxMarginPct,
    exceedanceCount: p.exceedanceCount, seriesCount: p.seriesCount,
    tightestLabel: null, tightestActualKw: null, tightestForecastKw: null, breachingLabels: [],
  }));
}

function buildBucketFromSamples(tsUtc: number, items: readonly SeriesMarginSample[]): BlendedEnvelopeBucket {
  const sorted = [...items].sort((a, b) => a.marginPct - b.marginPct);
  const margins = sorted.map((s) => s.marginPct);
  const worst = sorted[sorted.length - 1];
  return {
    tsUtc, minMarginPct: margins[0], p25MarginPct: quantileSorted(margins, 0.25),
    medianMarginPct: quantileSorted(margins, 0.5), p75MarginPct: quantileSorted(margins, 0.75),
    maxMarginPct: worst.marginPct, exceedanceCount: items.reduce((acc, s) => acc + s.exceedanceCount, 0),
    seriesCount: items.length, tightestLabel: worst.shortLabel, tightestActualKw: worst.actualKw,
    tightestForecastKw: worst.forecastKw, breachingLabels: sorted.filter((s) => s.marginPct > 0).map((s) => s.shortLabel),
  };
}

export function buildBlendedEnvelope(
  payload: ActiveModelPayload,
  selectedSeries: readonly ActiveModelSeriesPayload[],
  win: ForecastWindow,
): readonly BlendedEnvelopeBucket[] {
  const spanSec = win === "24h" ? 1800 : 43_200;
  const byTs = new Map<number, SeriesMarginSample[]>();
  for (const s of selectedSeries) {
    for (const sample of extractSeriesSamples(s, win, payload.asOfUtc, spanSec)) {
      const list = byTs.get(sample.tsUtc) ?? [];
      list.push(sample);
      byTs.set(sample.tsUtc, list);
    }
  }
  if (byTs.size > 0) {
    const allBuckets = [...byTs.entries()].sort(([a], [b]) => a - b).map(([ts, items]) => buildBucketFromSamples(ts, items));
    return allBuckets.length > MAX_ENVELOPE_BUCKETS ? allBuckets.slice(-MAX_ENVELOPE_BUCKETS) : allBuckets;
  }
  return payload.headroom30d && payload.headroom30d.length > 0 ? fromHeadroom30d(payload.headroom30d) : [];
}

export function downsampleSparkMax(values: readonly number[], maxPoints = 30): readonly number[] {
  if (values.length <= maxPoints || maxPoints <= 0) return values;
  const out: number[] = [];
  for (let i = 0; i < maxPoints; i += 1) {
    const start = Math.floor((i * values.length) / maxPoints);
    const end = Math.max(start + 1, Math.floor(((i + 1) * values.length) / maxPoints));
    let peak = values[start];
    for (let j = start + 1; j < end; j += 1) peak = Math.max(peak, values[j]);
    out.push(peak);
  }
  return out;
}

export function resolveHorizonSparkline(
  summarySpark: readonly number[] | undefined,
  payload: ActiveModelPayload | null,
  hydratedSeries?: readonly ActiveModelSeriesPayload[],
): readonly number[] {
  if (summarySpark && summarySpark.length >= 2) return downsampleSparkMax(summarySpark, 30);
  if (payload?.headroom30d && payload.headroom30d.length >= 2) {
    return downsampleSparkMax(payload.headroom30d.map((p) => p.maxMarginPct), 30);
  }
  if (!payload) return summarySpark ?? [];
  const env = buildBlendedEnvelope(payload, hydratedSeries ?? payload.series, "30d");
  if (env.length >= 2) return downsampleSparkMax(env.map((b) => b.maxMarginPct), 30);
  return summarySpark ?? [];
}

function peakLoadForSeries(series: ActiveModelSeriesPayload, win: ForecastWindow): number | null {
  let peak: number | null = null;
  if (win === "24h" && series.detail24h.length > 0) {
    for (const p of series.detail24h) {
      if (p.actualKw !== null && (peak === null || Math.abs(p.actualKw) > Math.abs(peak))) peak = p.actualKw;
    }
    return peak;
  }
  for (const b of series.hourly30d) {
    if (b.actualMaxKw !== null && (peak === null || Math.abs(b.actualMaxKw) > Math.abs(peak))) peak = b.actualMaxKw;
  }
  return peak ?? series.referenceMeanAbsActualKw ?? series.referenceMeanActualKw;
}

export function buildSeriesContributions(
  selectedSeries: readonly ActiveModelSeriesPayload[],
  allSeriesIds: readonly string[],
  win: ForecastWindow,
): readonly SeriesContribution[] {
  const wk: ActiveModelWindowKey = win === "24h" ? "24h" : "30d";
  return selectedSeries.map((s) => {
    const w = s.windows[wk];
    const slots = Math.max(w.scoredSlots, w.evaluatedSlots);
    const abstainedSlots = w.abstainedSlots > 0 ? w.abstainedSlots : inferAbstainedSlots(w.scoredSlots, w.evaluatedSlots);
    return {
      seriesId: s.seriesId, shortLabel: s.shortLabel, label: s.label,
      color: seriesColorForIndex(Math.max(0, allSeriesIds.indexOf(s.seriesId))),
      peakLoadKw: peakLoadForSeries(s, win), wqlPct: w.normalizedPinballPct, coveragePct: w.coveragePct,
      breaches: w.exceedanceCount, slots, abstainedSlots,
    };
  });
}

function geoMean(vals: readonly (number | null)[]): number | null {
  const valid = vals.filter((v): v is number => v !== null && Number.isFinite(v) && v >= 0);
  if (valid.length === 0) return null;
  if (valid.some((v) => v === 0)) return 0;
  return Math.exp(valid.reduce((acc, v) => acc + Math.log(v), 0) / valid.length);
}

function findWorstSeries(contribs: readonly SeriesContribution[]): SeriesContribution | null {
  let worst: SeriesContribution | null = null;
  for (const c of contribs) {
    if (c.coveragePct !== null && (!worst || worst.coveragePct === null || c.coveragePct < worst.coveragePct)) worst = c;
  }
  return worst ?? contribs[0] ?? null;
}

function findTightestBucket(envelope: readonly BlendedEnvelopeBucket[]): BlendedEnvelopeBucket | null {
  let peak: BlendedEnvelopeBucket | null = null;
  for (const b of envelope) { if (!peak || b.maxMarginPct > peak.maxMarginPct) peak = b; }
  return peak;
}

export function buildSuiteKpis(
  payload: ActiveModelPayload,
  selectedSeries: readonly ActiveModelSeriesPayload[],
  allSeriesIds: readonly string[],
  envelope: readonly BlendedEnvelopeBucket[],
  win: ForecastWindow,
  persistenceWqlPct: number | null,
): SuiteKpiSummary {
  const contribs = buildSeriesContributions(selectedSeries, allSeriesIds, win);
  const bw = selectedSeries.length === payload.series.length ? payload.blendedWindows?.[win] : undefined;
  const totalBreaches = bw ? bw.exceedanceCount : contribs.reduce((a, c) => a + c.breaches, 0);
  const totalSlots = bw ? Math.max(bw.scoredSlots, bw.evaluatedSlots) : contribs.reduce((a, c) => a + c.slots, 0);
  const totalAbstainedSlots = bw
    ? inferAbstainedSlots(bw.scoredSlots, bw.evaluatedSlots)
    : contribs.reduce((a, c) => a + c.abstainedSlots, 0);
  const geoMeanWqlPct = bw?.normalizedPinballPct ?? geoMean(contribs.map((c) => c.wqlPct));
  const deltaVsPersistencePct = geoMeanWqlPct !== null && persistenceWqlPct !== null && persistenceWqlPct > 0
    ? ((geoMeanWqlPct - persistenceWqlPct) / persistenceWqlPct) * 100 : null;
  const worstSeries = findWorstSeries(contribs);
  const tightest = findTightestBucket(envelope);
  const covered = Math.max(0, totalSlots - totalBreaches - totalAbstainedSlots);
  return {
    geoMeanWqlPct, deltaVsPersistencePct,
    pooledCoveragePct: bw?.coveragePct ?? (totalSlots > 0 ? (covered / totalSlots) * 100 : null),
    totalBreaches, totalSlots, totalAbstainedSlots, worstSeries,
    tightestMarginPct: tightest?.maxMarginPct ?? null,
    tightestSeriesLabel: tightest?.tightestLabel ?? worstSeries?.shortLabel ?? null,
  };
}

function collectAlignedTimestamps(sampleMaps: readonly Map<number, SeriesMarginSample>[]): readonly number[] {
  const tsSet = new Set<number>();
  for (const m of sampleMaps) for (const ts of m.keys()) tsSet.add(ts);
  const allTs = [...tsSet].sort((a, b) => a - b);
  return allTs.length > MAX_ENVELOPE_BUCKETS ? allTs.slice(-MAX_ENVELOPE_BUCKETS) : allTs;
}

export function buildMultiSeriesTimeline(
  selectedSeries: readonly ActiveModelSeriesPayload[],
  allSeriesIds: readonly string[],
  win: ForecastWindow,
  asOfUtc: number,
): MultiSeriesTimeline {
  const spanSec = win === "24h" ? 1800 : 43_200;
  const sampleMaps = selectedSeries.map((s) => new Map(extractSeriesSamples(s, win, asOfUtc, spanSec).map((pt) => [pt.tsUtc, pt])));
  const timestamps = collectAlignedTimestamps(sampleMaps);
  const seriesMeta = selectedSeries.map((s, i) => ({
    seriesId: s.seriesId, shortLabel: s.shortLabel,
    color: seriesColorForIndex(Math.max(0, allSeriesIds.indexOf(s.seriesId))),
    dash: MULTI_DASHES[i % MULTI_DASHES.length],
  }));
  let minM = -10;
  let maxM = 2;
  const slots = timestamps.map((ts) => seriesMeta.map((meta, idx) => {
    const hit = sampleMaps[idx].get(ts);
    if (hit) { minM = Math.min(minM, hit.marginPct); maxM = Math.max(maxM, hit.marginPct); }
    return {
      seriesId: meta.seriesId, shortLabel: meta.shortLabel, color: meta.color,
      marginPct: hit?.marginPct ?? null, actualKw: hit?.actualKw ?? null,
      forecastKw: hit?.forecastKw ?? null, isBreach: (hit?.marginPct ?? -1) > 0,
    };
  }));
  return { timestamps, seriesMeta, slots, contributions: buildSeriesContributions(selectedSeries, allSeriesIds, win), minMarginPct: minM, maxMarginPct: maxM };
}

function hourlyPinballParts(b: ActiveModelHourlyBucket, tau: number): { readonly shortfallKw: number; readonly excessKw: number; readonly pinballKw: number | null } {
  const denom = Math.max(1, b.evaluatedSlots ?? b.slotCount);
  if (b.shortfallSumKw !== undefined && b.excessSumKw !== undefined) {
    const shortfallKw = (tau * b.shortfallSumKw) / denom;
    const excessKw = ((1 - tau) * b.excessSumKw) / denom;
    return { shortfallKw, excessKw, pinballKw: shortfallKw + excessKw };
  }
  if (b.actualMaxKw !== null && b.forecastAtMaxActualKw !== null) {
    const pb = computeSlotPinball(b.actualMaxKw, b.forecastAtMaxActualKw, tau);
    return { shortfallKw: pb.shortfallCost, excessKw: pb.excessCost, pinballKw: pb.total };
  }
  return { shortfallKw: 0, excessKw: 0, pinballKw: null };
}

function buildSingleDetailPoints(
  series: ActiveModelSeriesPayload,
  startUtc: number,
  asOfUtc: number,
  tau: number,
  persistenceByTs: ReadonlyMap<number, number>,
): SingleSeriesPoint[] {
  return series.detail24h
    .filter((p) => p.tsUtc >= startUtc && p.tsUtc <= asOfUtc)
    .map((p) => {
      const pb = p.actualKw !== null && p.forecastKw !== null ? computeSlotPinball(p.actualKw, p.forecastKw, tau) : null;
      return {
        tsUtc: p.tsUtc, actualKw: p.actualKw, actualMinKw: null, forecastKw: p.forecastKw,
        persistenceKw: persistenceByTs.get(p.tsUtc) ?? null, isBreach: p.isExceedance,
        exceedanceCount: p.isExceedance ? 1 : 0, pinballKw: pb?.total ?? null,
        shortfallKw: pb?.shortfallCost ?? 0, excessKw: pb?.excessCost ?? 0,
      };
    });
}

function buildSingleHourlyPoints(
  series: ActiveModelSeriesPayload,
  startUtc: number,
  asOfUtc: number,
  tau: number,
  persistenceByTs: ReadonlyMap<number, number>,
): SingleSeriesPoint[] {
  const bucketSec = series.bucketSeconds ?? 3600;
  return series.hourly30d
    .filter((b) => b.bucketStartUtc + bucketSec >= startUtc && b.bucketStartUtc <= asOfUtc)
    .map((b) => ({
      tsUtc: b.bucketStartUtc + Math.round(bucketSec / 2),
      actualKw: b.actualMaxKw, actualMinKw: b.actualMinKw, forecastKw: b.forecastAtMaxActualKw,
      persistenceKw: persistenceByTs.get(b.bucketStartUtc) ?? null,
      isBreach: b.exceedanceCount > 0, exceedanceCount: b.exceedanceCount,
      ...hourlyPinballParts(b, tau),
    }));
}

function extractOutlook(series: ActiveModelSeriesPayload): readonly { readonly tsUtc: number; readonly forecastKw: number }[] {
  const outlook = series.forwardOutlook;
  if (!outlook) return [];
  if (outlook.points.length > 0) return outlook.points.map((p) => ({ tsUtc: p.tsUtc, forecastKw: p.forecastKw }));
  const half = Math.round((outlook.resolutionSeconds || 3600) / 2);
  return outlook.buckets.map((b) => ({ tsUtc: b.bucketStartUtc + half, forecastKw: b.forecastMaxKw }));
}

export function buildSingleSeriesModel(
  series: ActiveModelSeriesPayload,
  win: ForecastWindow,
  asOfUtc: number,
  tau: number,
  showOutlook: boolean,
  persistenceByTs: ReadonlyMap<number, number>,
): SingleSeriesModel {
  const startUtc = asOfUtc - WINDOW_SECS[win];
  const hasDetail24h = series.detail24h.length > 0;
  const points = win === "24h" && hasDetail24h
    ? buildSingleDetailPoints(series, startUtc, asOfUtc, tau, persistenceByTs)
    : buildSingleHourlyPoints(series, startUtc, asOfUtc, tau, persistenceByTs);
  const outlookPoints = showOutlook ? extractOutlook(series) : [];
  const allVals = [...points.flatMap((p) => [p.actualKw, p.actualMinKw, p.forecastKw, p.persistenceKw]), ...outlookPoints.map((o) => o.forecastKw)];
  return { points, outlookPoints, scale: pickPowerScale(allVals), hasDetail24h };
}
