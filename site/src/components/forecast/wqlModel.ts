import type {
  ActiveModelHourlyBucket,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
} from "../../data/types";
import { computeSlotPinball } from "../pinballDiagnostics";
import { resolveSeriesScale, type ForecastWindow } from "./headroomModel";

export interface BlendedWqlBucket {
  readonly tsUtc: number;
  readonly geoMeanWqlPct: number;
  readonly breachingCount: number;
  readonly seriesCount: number;
  readonly totalExceedances: number;
  readonly breachingLabels: readonly string[];
}

interface SeriesBucketAcc {
  pinballSum: number;
  evalCount: number;
  exceedanceCount: number;
}

interface SeriesWqlSample {
  readonly shortLabel: string;
  readonly wqlPct: number;
  readonly exceedanceCount: number;
}

const WINDOW_SECS: Readonly<Record<ForecastWindow, number>> = { "24h": 86_400, "30d": 30 * 86_400 };
const BUCKET_SPANS: Readonly<Record<ForecastWindow, number>> = { "24h": 1_800, "30d": 43_200 };
const MAX_WQL_BUCKETS: Readonly<Record<ForecastWindow, number>> = { "24h": 48, "30d": 60 };
const GEO_MEAN_FLOOR = 1e-5;

function addToAcc(
  map: Map<number, SeriesBucketAcc>,
  key: number,
  pinball: number,
  evalCount: number,
  exceedances: number,
): void {
  const prev = map.get(key);
  if (prev) {
    prev.pinballSum += pinball;
    prev.evalCount += evalCount;
    prev.exceedanceCount += exceedances;
    return;
  }
  map.set(key, { pinballSum: pinball, evalCount, exceedanceCount: exceedances });
}

function resolveHourlyEvalSlots(b: ActiveModelHourlyBucket): number {
  if (b.evaluatedSlots !== undefined && Number.isFinite(b.evaluatedSlots)) {
    return Math.max(0, b.evaluatedSlots);
  }
  if (b.slotCount > 0) return Math.max(0, b.slotCount - b.abstainedCount);
  return 1;
}

function resolveHourlyContribution(
  b: ActiveModelHourlyBucket,
  tau: number,
): { readonly pinball: number; readonly evalCount: number } | null {
  const evalCount = resolveHourlyEvalSlots(b);
  if (evalCount <= 0) return null;
  if (b.pinballSumKw !== undefined && Number.isFinite(b.pinballSumKw)) {
    return { pinball: Math.max(0, b.pinballSumKw), evalCount };
  }
  if (
    b.shortfallSumKw !== undefined && b.excessSumKw !== undefined
    && Number.isFinite(b.shortfallSumKw) && Number.isFinite(b.excessSumKw)
  ) {
    return { pinball: Math.max(0, b.shortfallSumKw * tau + b.excessSumKw * (1 - tau)), evalCount };
  }
  if (
    b.actualMaxKw !== null && b.forecastAtMaxActualKw !== null
    && Number.isFinite(b.actualMaxKw) && Number.isFinite(b.forecastAtMaxActualKw)
  ) {
    const pb = computeSlotPinball(b.actualMaxKw, b.forecastAtMaxActualKw, tau).total;
    return { pinball: pb * evalCount, evalCount };
  }
  return null;
}

function collectDetailWqlBuckets(
  series: ActiveModelSeriesPayload,
  startUtc: number,
  asOfUtc: number,
  bucketSpanSec: number,
  tau: number,
): Map<number, SeriesBucketAcc> {
  const byBucket = new Map<number, SeriesBucketAcc>();
  for (const p of series.detail24h) {
    if (p.tsUtc < startUtc || p.tsUtc > asOfUtc) continue;
    if (p.actualKw === null || p.forecastKw === null) continue;
    if (!Number.isFinite(p.actualKw) || !Number.isFinite(p.forecastKw)) continue;
    const bTs = Math.floor(p.tsUtc / bucketSpanSec) * bucketSpanSec;
    const pb = computeSlotPinball(p.actualKw, p.forecastKw, tau).total;
    addToAcc(byBucket, bTs, pb, 1, p.isExceedance ? 1 : 0);
  }
  return byBucket;
}

function collectHourlyWqlBuckets(
  series: ActiveModelSeriesPayload,
  startUtc: number,
  asOfUtc: number,
  bucketSpanSec: number,
  tau: number,
): Map<number, SeriesBucketAcc> {
  const byBucket = new Map<number, SeriesBucketAcc>();
  const step = series.bucketSeconds ?? 3600;
  for (const b of series.hourly30d) {
    if (b.bucketStartUtc + step < startUtc || b.bucketStartUtc > asOfUtc) continue;
    const contrib = resolveHourlyContribution(b, tau);
    if (!contrib) continue;
    const bTs = Math.floor(b.bucketStartUtc / bucketSpanSec) * bucketSpanSec;
    addToAcc(byBucket, bTs, contrib.pinball, contrib.evalCount, b.exceedanceCount);
  }
  return byBucket;
}

function computeGeoMeanWqlPct(samples: readonly SeriesWqlSample[]): number {
  if (samples.length === 0 || samples.every((s) => s.wqlPct <= 0)) return 0;
  const logSum = samples.reduce((acc, s) => acc + Math.log(Math.max(GEO_MEAN_FLOOR, s.wqlPct)), 0);
  return Math.exp(logSum / samples.length);
}

function buildWqlBucket(tsUtc: number, samples: readonly SeriesWqlSample[]): BlendedWqlBucket {
  const breaching = samples
    .filter((s) => s.exceedanceCount > 0)
    .sort((a, b) => b.exceedanceCount - a.exceedanceCount || b.wqlPct - a.wqlPct);
  return {
    tsUtc,
    geoMeanWqlPct: computeGeoMeanWqlPct(samples),
    breachingCount: breaching.length,
    seriesCount: samples.length,
    totalExceedances: samples.reduce((acc, s) => acc + s.exceedanceCount, 0),
    breachingLabels: breaching.map((s) => s.shortLabel),
  };
}

export function buildBlendedWqlBuckets(
  payload: ActiveModelPayload,
  allSeries: readonly ActiveModelSeriesPayload[],
  win: ForecastWindow,
): readonly BlendedWqlBucket[] {
  const spanSec = BUCKET_SPANS[win];
  const startUtc = payload.asOfUtc - WINDOW_SECS[win];
  const tau = payload.targetQuantile;
  const byTs = new Map<number, SeriesWqlSample[]>();
  for (const s of allSeries) {
    const scale = resolveSeriesScale(s);
    if (scale === null || !Number.isFinite(scale) || scale <= 0) continue;
    const perBucket = win === "24h" && s.detail24h.length > 0
      ? collectDetailWqlBuckets(s, startUtc, payload.asOfUtc, spanSec, tau)
      : collectHourlyWqlBuckets(s, startUtc, payload.asOfUtc, spanSec, tau);
    for (const [bTs, acc] of perBucket) {
      if (acc.evalCount <= 0) continue;
      const list = byTs.get(bTs) ?? [];
      list.push({ shortLabel: s.shortLabel, wqlPct: (acc.pinballSum / acc.evalCount / scale) * 100, exceedanceCount: acc.exceedanceCount });
      byTs.set(bTs, list);
    }
  }
  const sorted = [...byTs.entries()].sort(([a], [b]) => a - b).map(([ts, items]) => buildWqlBucket(ts, items));
  const maxBuckets = MAX_WQL_BUCKETS[win];
  return sorted.length > maxBuckets ? sorted.slice(-maxBuckets) : sorted;
}
