import type { ActiveModelSeriesPayload } from "../../data/types";
import { seriesColorForIndex } from "../modelsTraceModel";
import { resolveSeriesScale, type ForecastWindow } from "./headroomModel";

export interface OutlookSeriesPoint {
  readonly tsUtc: number;
  readonly pctOfMean: number;
  readonly valueKw: number;
  readonly minKw: number | null;
  readonly forecasterId: string | null;
}

export interface OutlookSeriesCurve {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly label: string;
  readonly color: string;
  readonly scaleKw: number;
  readonly actualPoints: readonly OutlookSeriesPoint[];
  readonly forecastPoints: readonly OutlookSeriesPoint[];
  readonly forwardPoints: readonly OutlookSeriesPoint[];
  readonly maxForecastKw: number | null;
  readonly maxForecastUtc: number | null;
  readonly meanForecastKw: number | null;
  readonly latestForecasterId: string | null;
}

export interface ForwardOutlookModel {
  readonly startUtc: number;
  readonly asOfUtc: number;
  readonly endUtc: number;
  readonly minPct: number;
  readonly maxPct: number;
  readonly curves: readonly OutlookSeriesCurve[];
  readonly hasForward: boolean;
}

const WINDOW_SECS: Readonly<Record<ForecastWindow, number>> = { "24h": 86_400, "30d": 30 * 86_400 };
const MAX_HISTORY_PTS = 96;

export function hasSeriesForwardOutlook(series: ActiveModelSeriesPayload): boolean {
  const fo = series.forwardOutlook;
  return Boolean(fo && (fo.points.length > 0 || fo.buckets.length > 0));
}

function downsamplePoints(points: readonly OutlookSeriesPoint[], maxCount: number): readonly OutlookSeriesPoint[] {
  if (points.length <= maxCount) return points;
  const out: OutlookSeriesPoint[] = [];
  for (let i = 0; i < maxCount; i += 1) {
    const start = Math.floor((i * points.length) / maxCount);
    const end = Math.max(start + 1, Math.floor(((i + 1) * points.length) / maxCount));
    let best = points[start];
    for (let j = start + 1; j < end; j += 1) {
      if (points[j].valueKw > best.valueKw) best = points[j];
    }
    out.push(best);
  }
  return out;
}

function extractHistoryPoints(
  series: ActiveModelSeriesPayload,
  scaleKw: number,
  win: ForecastWindow,
  startUtc: number,
  asOfUtc: number,
): { readonly actualPoints: readonly OutlookSeriesPoint[]; readonly forecastPoints: readonly OutlookSeriesPoint[] } {
  const actuals: OutlookSeriesPoint[] = [];
  const forecasts: OutlookSeriesPoint[] = [];
  if (win === "24h" && series.detail24h.length > 0) {
    for (const p of series.detail24h) {
      if (p.tsUtc < startUtc || p.tsUtc > asOfUtc) continue;
      if (p.actualKw !== null) actuals.push({ tsUtc: p.tsUtc, pctOfMean: (p.actualKw / scaleKw) * 100, valueKw: p.actualKw, minKw: null, forecasterId: null });
      if (p.forecastKw !== null) forecasts.push({ tsUtc: p.tsUtc, pctOfMean: (p.forecastKw / scaleKw) * 100, valueKw: p.forecastKw, minKw: null, forecasterId: null });
    }
  } else {
    const half = Math.round((series.bucketSeconds ?? 3600) / 2);
    for (const b of series.hourly30d) {
      const ts = b.bucketStartUtc + half;
      if (b.bucketStartUtc + half * 2 < startUtc || b.bucketStartUtc > asOfUtc) continue;
      if (b.actualMaxKw !== null) actuals.push({ tsUtc: ts, pctOfMean: (b.actualMaxKw / scaleKw) * 100, valueKw: b.actualMaxKw, minKw: b.actualMinKw, forecasterId: null });
      if (b.forecastAtMaxActualKw !== null) forecasts.push({ tsUtc: ts, pctOfMean: (b.forecastAtMaxActualKw / scaleKw) * 100, valueKw: b.forecastAtMaxActualKw, minKw: null, forecasterId: null });
    }
  }
  return {
    actualPoints: downsamplePoints(actuals, MAX_HISTORY_PTS),
    forecastPoints: downsamplePoints(forecasts, MAX_HISTORY_PTS),
  };
}

function extractForwardPoints(series: ActiveModelSeriesPayload, scaleKw: number): readonly OutlookSeriesPoint[] {
  const fo = series.forwardOutlook;
  if (!fo) return [];
  if (fo.points.length > 0) {
    return fo.points.map((p) => ({
      tsUtc: p.tsUtc, pctOfMean: (p.forecastKw / scaleKw) * 100,
      valueKw: p.forecastKw, minKw: null, forecasterId: p.forecasterId,
    }));
  }
  const half = Math.round((fo.resolutionSeconds || 3600) / 2);
  return fo.buckets.map((b) => ({
    tsUtc: b.bucketStartUtc + half, pctOfMean: (b.forecastMaxKw / scaleKw) * 100,
    valueKw: b.forecastMaxKw, minKw: b.forecastMinKw, forecasterId: b.forecasterId,
  }));
}

function buildCurve(
  series: ActiveModelSeriesPayload,
  allSeriesIds: readonly string[],
  win: ForecastWindow,
  startUtc: number,
  asOfUtc: number,
): OutlookSeriesCurve | null {
  const scaleKw = resolveSeriesScale(series);
  if (scaleKw === null || scaleKw <= 0) return null;
  const hist = extractHistoryPoints(series, scaleKw, win, startUtc, asOfUtc);
  const forwardPoints = extractForwardPoints(series, scaleKw);
  if (hist.actualPoints.length === 0 && hist.forecastPoints.length === 0 && forwardPoints.length === 0) return null;
  const fo = series.forwardOutlook;
  const lastFwd = forwardPoints.length > 0 ? forwardPoints[forwardPoints.length - 1] : null;
  return {
    seriesId: series.seriesId, shortLabel: series.shortLabel, label: series.label,
    color: seriesColorForIndex(Math.max(0, allSeriesIds.indexOf(series.seriesId))),
    scaleKw, actualPoints: hist.actualPoints, forecastPoints: hist.forecastPoints, forwardPoints,
    maxForecastKw: fo?.maxForecastKw ?? null, maxForecastUtc: fo?.maxForecastUtc ?? null,
    meanForecastKw: fo?.meanForecastKw ?? null, latestForecasterId: lastFwd?.forecasterId ?? null,
  };
}

export function buildForwardOutlookModel(
  selectedSeries: readonly ActiveModelSeriesPayload[],
  allSeriesIds: readonly string[],
  win: ForecastWindow,
  asOfUtc: number,
): ForwardOutlookModel {
  const startUtc = asOfUtc - WINDOW_SECS[win];
  const curves = selectedSeries
    .map((s) => buildCurve(s, allSeriesIds, win, startUtc, asOfUtc))
    .filter((c): c is OutlookSeriesCurve => c !== null);
  const allPts = curves.flatMap((c) => [...c.actualPoints, ...c.forecastPoints, ...c.forwardPoints]);
  const endUtc = allPts.reduce((mx, p) => Math.max(mx, p.tsUtc), asOfUtc);
  const pcts = allPts.map((p) => p.pctOfMean).filter(Number.isFinite);
  const minPct = pcts.length > 0 ? Math.min(0, Math.min(...pcts)) : 0;
  const maxPct = pcts.length > 0 ? Math.max(120, Math.max(...pcts)) : 200;
  return {
    startUtc, asOfUtc, endUtc, minPct, maxPct, curves,
    hasForward: curves.some((c) => c.forwardPoints.length > 0),
  };
}

export function findNearestPoint<T extends { readonly tsUtc: number }>(
  points: readonly T[],
  targetTs: number,
  maxGapSec?: number,
): T | null {
  if (points.length === 0) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].tsUtc < targetTs) lo = mid + 1;
    else hi = mid;
  }
  const cand = points[lo];
  const prev = lo > 0 ? points[lo - 1] : null;
  const best = prev && Math.abs(prev.tsUtc - targetTs) <= Math.abs(cand.tsUtc - targetTs) ? prev : cand;
  if (maxGapSec !== undefined && Math.abs(best.tsUtc - targetTs) > maxGapSec) return null;
  return best;
}
