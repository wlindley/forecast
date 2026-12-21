import {
  formatLocalShortDate,
  formatLocalTime,
} from "../data/timeFormat";
import type { ModelsTrace } from "../data/types";

export const TRACE_W = 760;
export const TRACE_H = 250;
export const TRACE_PAD_L = 62;
export const TRACE_PAD_R = 16;
export const TRACE_PAD_T = 22;
export const TRACE_PAD_B = 34;

export type TraceViewMode = "detail" | "hourly";

export const SERIES_COLORS: readonly string[] = [
  "var(--series-0)",
  "var(--series-1)",
  "var(--series-2)",
  "var(--series-3)",
  "var(--series-4)",
  "var(--series-5)",
  "var(--series-6)",
  "var(--series-7)",
  "var(--series-8)",
  "var(--series-9)",
  "var(--series-10)",
  "var(--series-11)",
];

export const SERIES_TINT_BGS: readonly string[] = [
  "var(--series-0-bg, var(--panel-alt))",
  "var(--series-1-bg, var(--panel-alt))",
  "var(--series-2-bg, var(--panel-alt))",
  "var(--series-3-bg, var(--panel-alt))",
  "var(--series-4-bg, var(--panel-alt))",
  "var(--series-5-bg, var(--panel-alt))",
  "var(--series-6-bg, var(--panel-alt))",
  "var(--series-7-bg, var(--panel-alt))",
  "var(--series-8-bg, var(--panel-alt))",
  "var(--series-9-bg, var(--panel-alt))",
  "var(--series-10-bg, var(--panel-alt))",
  "var(--series-11-bg, var(--panel-alt))",
];

export function seriesColorForIndex(index: number): string {
  return SERIES_COLORS[index % SERIES_COLORS.length];
}

export function seriesTintBgForIndex(index: number): string {
  return SERIES_TINT_BGS[index % SERIES_TINT_BGS.length];
}

export interface TraceAxisTick { readonly pos: number; readonly label: string; }
export interface TraceChartModel {
  readonly hasData: boolean;
  readonly bandPaths: readonly string[];
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly baselinePath: string;
  readonly yTicks: readonly TraceAxisTick[];
  readonly xTicks: readonly TraceAxisTick[];
}

export interface OverlaySeriesCurve {
  readonly seriesId: string;
  readonly color: string;
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly peakAbsActualKw: number | null;
}

export interface OverlayTraceChartModel {
  readonly hasData: boolean;
  readonly startUtc: number;
  readonly endUtc: number;
  readonly curves: readonly OverlaySeriesCurve[];
  readonly peakRefY: number | null;
  readonly yTicks: readonly TraceAxisTick[];
  readonly xTicks: readonly TraceAxisTick[];
}

interface Scale {
  readonly startUtc: number;
  readonly endUtc: number;
  readonly minY: number;
  readonly maxY: number;
  readonly yTickVals: readonly number[];
  readonly xOf: (ts: number) => number;
  readonly yOf: (val: number) => number;
}

export function computeNiceTicks(rawMin: number, rawMax: number, maxTicks = 6): readonly number[] {
  const lo = rawMin >= 0 ? 0 : rawMin;
  const hi = rawMax <= lo ? lo + 1 : rawMax;
  const rawStep = (hi - lo) / Math.max(1, maxTicks - 1);
  const mag = 10 ** Math.floor(Math.log10(rawStep));
  const norm = rawStep / mag;
  const niceMult = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  const step = niceMult * mag;
  const niceMin = Math.floor(lo / step) * step;
  const niceMax = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  for (let v = niceMin; v <= niceMax + step * 1e-6; v += step) {
    ticks.push(Math.abs(v) < 1e-9 ? 0 : Number(v.toPrecision(10)));
  }
  return ticks;
}

function makeScale(startUtc: number, endUtc: number, vals: readonly number[]): Scale {
  const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
  const rawMax = vals.length > 0 ? Math.max(...vals) : 1;
  const yTickVals = computeNiceTicks(rawMin, rawMax, 6);
  const minY = yTickVals[0];
  const maxY = yTickVals[yTickVals.length - 1];
  const spanX = Math.max(1, endUtc - startUtc);
  const spanY = Math.max(1e-6, maxY - minY);
  const plotW = TRACE_W - TRACE_PAD_L - TRACE_PAD_R;
  const plotH = TRACE_H - TRACE_PAD_T - TRACE_PAD_B;
  return {
    startUtc, endUtc, minY, maxY, yTickVals,
    xOf: (ts) => TRACE_PAD_L + Math.max(0, Math.min(1, (ts - startUtc) / spanX)) * plotW,
    yOf: (v) => TRACE_PAD_T + plotH - Math.max(0, Math.min(1, (v - minY) / spanY)) * plotH,
  };
}

function linePath(pts: readonly (readonly [number, number | null])[], s: Scale): string {
  const segs: string[] = [];
  let open = false;
  for (const [ts, val] of pts) {
    if (val === null) { open = false; continue; }
    segs.push(`${open ? "L" : "M"} ${s.xOf(ts).toFixed(1)} ${s.yOf(val).toFixed(1)}`);
    open = true;
  }
  return segs.join(" ");
}

function bandPaths(pts: readonly (readonly [number, number | null, number | null])[], s: Scale): readonly string[] {
  const paths: string[] = [];
  let run: [number, number, number][] = [];
  const flush = (): void => {
    if (run.length >= 2) {
      const upper = run.map(([ts, , hi], i) => `${i === 0 ? "M" : "L"} ${s.xOf(ts).toFixed(1)} ${s.yOf(hi).toFixed(1)}`);
      const lower = [...run].reverse().map(([ts, lo]) => `L ${s.xOf(ts).toFixed(1)} ${s.yOf(lo).toFixed(1)}`);
      paths.push(`${upper.join(" ")} ${lower.join(" ")} Z`);
    }
    run = [];
  };
  for (const [ts, lo, hi] of pts) {
    if (lo === null || hi === null) { flush(); continue; }
    run.push([ts, lo, hi]);
  }
  flush();
  return paths;
}

function formatKwTick(v: number): string {
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `${Number((v / 1_000_000).toFixed(2))}M`;
  if (abs >= 1000) return `${Number((v / 1000).toFixed(2))}k`;
  return Number.isInteger(v) || abs >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function formatPctTick(v: number): string {
  return `${Math.round(v)}%`;
}

export function formatTraceXTick(ts: number, spanSeconds: number, timeZone?: string): string {
  if (spanSeconds <= 86400) return formatLocalTime(ts, timeZone);
  if (spanSeconds <= 86400 * 3) return `${formatLocalShortDate(ts, timeZone)} ${formatLocalTime(ts, timeZone)}`;
  return formatLocalShortDate(ts, timeZone);
}

function buildAxes(
  s: Scale, formatY: (v: number) => string, timeZone?: string,
): { readonly yTicks: readonly TraceAxisTick[]; readonly xTicks: readonly TraceAxisTick[] } {
  const yTicks = s.yTickVals.map((val) => ({ pos: s.yOf(val), label: formatY(val) }));
  const span = s.endUtc - s.startUtc;
  const xTicks = [0, 1, 2, 3, 4].map((i) => {
    const ts = Math.round(s.startUtc + (span * i) / 4);
    return { pos: s.xOf(ts), label: formatTraceXTick(ts, span, timeZone) };
  });
  return { yTicks, xTicks };
}

function buildDetailModel(trace: ModelsTrace, timeZone?: string): TraceChartModel {
  const pts = trace.detailTail;
  const vals = pts.flatMap((p) => [p.actualKw, p.forecastKw, p.baselineKw]).filter((v): v is number => v !== null);
  const startUtc = pts.length > 0 ? pts[0].tsUtc : 0;
  const endUtc = pts.length > 0 ? pts[pts.length - 1].tsUtc : 3600;
  const s = makeScale(startUtc, endUtc, vals);
  return {
    hasData: vals.length > 0, bandPaths: [],
    actualPath: linePath(pts.map((p) => [p.tsUtc, p.actualKw] as const), s),
    forecastPath: linePath(pts.map((p) => [p.tsUtc, p.forecastKw] as const), s),
    baselinePath: linePath(pts.map((p) => [p.tsUtc, p.baselineKw] as const), s),
    ...buildAxes(s, formatKwTick, timeZone),
  };
}

function buildHourlyModel(trace: ModelsTrace, timeZone?: string): TraceChartModel {
  const buckets = trace.hourly;
  const bucketSec = trace.bucketSeconds ?? 3600;
  const half = Math.round(bucketSec / 2);
  const vals = buckets
    .flatMap((b) => [b.actualMinKw, b.actualMaxKw, b.forecastAtMaxActualKw])
    .filter((v): v is number => v !== null);
  const startUtc = buckets.length > 0 ? buckets[0].bucketStartUtc : 0;
  const endUtc = buckets.length > 0 ? buckets[buckets.length - 1].bucketStartUtc + bucketSec : bucketSec;
  const s = makeScale(startUtc, endUtc, vals);
  const mid = (bStart: number): number => Math.max(startUtc, Math.min(endUtc, bStart + half));
  return {
    hasData: vals.length > 0,
    bandPaths: bandPaths(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMinKw, b.actualMaxKw] as const), s),
    actualPath: linePath(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMaxKw] as const), s),
    forecastPath: linePath(buckets.map((b) => [mid(b.bucketStartUtc), b.forecastAtMaxActualKw] as const), s),
    baselinePath: "", ...buildAxes(s, formatKwTick, timeZone),
  };
}

export function buildTraceChartModel(
  trace: ModelsTrace, viewMode: TraceViewMode, timeZone?: string,
): TraceChartModel {
  return viewMode === "detail" ? buildDetailModel(trace, timeZone) : buildHourlyModel(trace, timeZone);
}

interface NormalizedSeriesData {
  readonly trace: ModelsTrace;
  readonly color: string;
  readonly peak: number | null;
  readonly actualPts: readonly (readonly [number, number | null])[];
  readonly forecastPts: readonly (readonly [number, number | null])[];
  readonly startUtc: number | null;
  readonly endUtc: number | null;
}

export function computePeakAbsActual(trace: ModelsTrace, viewMode: TraceViewMode): number | null {
  const actuals = viewMode === "detail"
    ? trace.detailTail.map((p) => p.actualKw)
    : trace.hourly.flatMap((b) => [b.actualMaxKw, b.actualMinKw]);
  const maxActual = actuals.reduce<number>((m, v) => (v === null ? m : Math.max(m, Math.abs(v))), 0);
  if (maxActual > 0) return maxActual;
  const forecasts = viewMode === "detail"
    ? trace.detailTail.map((p) => p.forecastKw)
    : trace.hourly.map((b) => b.forecastAtMaxActualKw);
  const maxForecast = forecasts.reduce<number>((m, v) => (v === null ? m : Math.max(m, Math.abs(v))), 0);
  return maxForecast > 0 ? maxForecast : null;
}

function normVal(v: number | null, peak: number | null): number | null {
  if (v === null || peak === null || peak <= 0) return null;
  return (v / peak) * 100;
}

function extractNormalizedSeries(
  trace: ModelsTrace, viewMode: TraceViewMode, color: string,
): NormalizedSeriesData {
  const peak = computePeakAbsActual(trace, viewMode);
  if (viewMode === "detail") {
    const pts = trace.detailTail;
    return {
      trace, color, peak,
      actualPts: pts.map((p) => [p.tsUtc, normVal(p.actualKw, peak)] as const),
      forecastPts: pts.map((p) => [p.tsUtc, normVal(p.forecastKw, peak)] as const),
      startUtc: pts.length > 0 ? pts[0].tsUtc : null,
      endUtc: pts.length > 0 ? pts[pts.length - 1].tsUtc : null,
    };
  }
  const buckets = trace.hourly;
  const bucketSec = trace.bucketSeconds ?? 3600;
  const half = Math.round(bucketSec / 2);
  const startUtc = buckets.length > 0 ? buckets[0].bucketStartUtc : null;
  const endUtc = buckets.length > 0 ? buckets[buckets.length - 1].bucketStartUtc + bucketSec : null;
  const mid = (bStart: number): number => (startUtc !== null && endUtc !== null ? Math.max(startUtc, Math.min(endUtc, bStart + half)) : bStart + half);
  return {
    trace, color, peak,
    actualPts: buckets.map((b) => [mid(b.bucketStartUtc), normVal(b.actualMaxKw, peak)] as const),
    forecastPts: buckets.map((b) => [mid(b.bucketStartUtc), normVal(b.forecastAtMaxActualKw, peak)] as const),
    startUtc, endUtc,
  };
}

export function buildOverlayTraceChartModel(
  traces: readonly ModelsTrace[],
  viewMode: TraceViewMode,
  colorBySeries: ReadonlyMap<string, string>,
  timeZone?: string,
): OverlayTraceChartModel {
  const extracted = traces.map((t, idx) =>
    extractNormalizedSeries(t, viewMode, colorBySeries.get(t.seriesId) ?? seriesColorForIndex(idx)),
  );
  const starts = extracted.map((e) => e.startUtc).filter((v): v is number => v !== null);
  const ends = extracted.map((e) => e.endUtc).filter((v): v is number => v !== null);
  const startUtc = starts.length > 0 ? Math.min(...starts) : 0;
  const endUtc = ends.length > 0 ? Math.max(...ends) : 3600;
  const allVals = extracted.flatMap((e) => [
    ...e.actualPts.map(([, v]) => v),
    ...e.forecastPts.map(([, v]) => v),
  ]).filter((v): v is number => v !== null);
  const s = makeScale(startUtc, endUtc, allVals);
  const peakRefY = s.minY <= 100 && s.maxY >= 100 ? s.yOf(100) : null;
  const curves: OverlaySeriesCurve[] = extracted.map((e) => ({
    seriesId: e.trace.seriesId,
    color: e.color,
    actualPath: linePath(e.actualPts, s),
    forecastPath: linePath(e.forecastPts, s),
    peakAbsActualKw: e.peak,
  }));
  return {
    hasData: allVals.length > 0,
    startUtc,
    endUtc,
    curves,
    peakRefY,
    ...buildAxes(s, formatPctTick, timeZone),
  };
}
