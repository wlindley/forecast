/**
 * Pure SVG geometry projection for backtest Forecast vs. Actual traces.
 *
 * User docs:
 *   Call `buildTraceChartModel(trace, viewMode, timeZone)` to project either
 *   `detailTail` (5-minute actual, forecast, optional persistence baseline,
 *   exceedances) or `hourly` (min–max actual band, hourly peak actual, paired
 *   forecast, exceedances) into local-time SVG coordinates.
 *
 * Maintainer docs:
 *   Depends only on `../data/timeFormat` and `../data/types`. Keeps SVG math
 *   pure and side-effect free so React views stay declarative and concise.
 */
import { formatLocalAxisLabel, formatLocalDateTime, type AxisWindow } from "../data/timeFormat";
import type { ModelsTrace } from "../data/types";

export const TRACE_W = 760;
export const TRACE_H = 250;
export const TRACE_PAD_L = 62;
export const TRACE_PAD_R = 16;
export const TRACE_PAD_T = 22;
export const TRACE_PAD_B = 34;

export type TraceViewMode = "detail" | "hourly";

export interface TraceMarker { readonly key: string; readonly x: number; readonly y: number; readonly tooltip: string; }
export interface TraceAxisTick { readonly pos: number; readonly label: string; }
export interface TraceChartModel {
  readonly hasData: boolean;
  readonly bandPaths: readonly string[];
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly baselinePath: string;
  readonly exceedances: readonly TraceMarker[];
  readonly yTicks: readonly TraceAxisTick[];
  readonly xTicks: readonly TraceAxisTick[];
}

interface Scale {
  readonly startUtc: number;
  readonly endUtc: number;
  readonly minY: number;
  readonly maxY: number;
  readonly xOf: (ts: number) => number;
  readonly yOf: (val: number) => number;
}

function makeScale(startUtc: number, endUtc: number, vals: readonly number[]): Scale {
  const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
  const rawMax = vals.length > 0 ? Math.max(...vals) : 1;
  const pad = Math.max(1, (rawMax - rawMin) * 0.08);
  const minY = rawMin >= 0 ? Math.max(0, rawMin - pad) : rawMin - pad;
  const maxY = rawMax + pad;
  const spanX = Math.max(1, endUtc - startUtc);
  const spanY = Math.max(1e-6, maxY - minY);
  const plotW = TRACE_W - TRACE_PAD_L - TRACE_PAD_R;
  const plotH = TRACE_H - TRACE_PAD_T - TRACE_PAD_B;
  return {
    startUtc, endUtc, minY, maxY,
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
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function buildAxes(
  s: Scale, axisWindow: AxisWindow, timeZone?: string,
): { readonly yTicks: readonly TraceAxisTick[]; readonly xTicks: readonly TraceAxisTick[] } {
  const yTicks = [0, 1, 2, 3].map((i) => {
    const val = s.minY + ((s.maxY - s.minY) * i) / 3;
    return { pos: s.yOf(val), label: formatKwTick(val) };
  });
  const xTicks = [0, 1, 2, 3, 4].map((i) => {
    const ts = Math.round(s.startUtc + ((s.endUtc - s.startUtc) * i) / 4);
    return { pos: s.xOf(ts), label: formatLocalAxisLabel(ts, axisWindow, timeZone) };
  });
  return { yTicks, xTicks };
}

function excTooltip(ts: number, actual: number, forecast: number, shortfall: number, timeZone?: string): string {
  return `${formatLocalDateTime(ts, timeZone)} · Actual ${actual.toFixed(1)} kW > Forecast ${forecast.toFixed(1)} kW (shortfall ${shortfall.toFixed(1)} kW)`;
}

function buildDetailModel(trace: ModelsTrace, timeZone?: string): TraceChartModel {
  const pts = trace.detailTail;
  const vals = pts.flatMap((p) => [p.actualKw, p.forecastKw, p.baselineKw]).filter((v): v is number => v !== null);
  const startUtc = pts.length > 0 ? pts[0].tsUtc : 0;
  const endUtc = pts.length > 0 ? pts[pts.length - 1].tsUtc : 3600;
  const s = makeScale(startUtc, endUtc, vals);
  const exceedances: TraceMarker[] = pts
    .filter((p) => p.isExceedance && p.actualKw !== null && p.forecastKw !== null)
    .map((p) => ({
      key: `dexc-${p.tsUtc}`, x: s.xOf(p.tsUtc), y: s.yOf(p.actualKw!),
      tooltip: excTooltip(p.tsUtc, p.actualKw!, p.forecastKw!, p.actualKw! - p.forecastKw!, timeZone),
    }));
  const axisWindow: AxisWindow = endUtc - startUtc > 86400 ? "7d" : "24h";
  return {
    hasData: vals.length > 0, bandPaths: [],
    actualPath: linePath(pts.map((p) => [p.tsUtc, p.actualKw] as const), s),
    forecastPath: linePath(pts.map((p) => [p.tsUtc, p.forecastKw] as const), s),
    baselinePath: linePath(pts.map((p) => [p.tsUtc, p.baselineKw] as const), s),
    exceedances, ...buildAxes(s, axisWindow, timeZone),
  };
}

function buildHourlyModel(trace: ModelsTrace, timeZone?: string): TraceChartModel {
  const buckets = trace.hourly;
  const vals = [
    ...buckets.flatMap((b) => [b.actualMinKw, b.actualMaxKw, b.forecastAtMaxActualKw]),
    ...trace.exceedances.flatMap((e) => [e.actualKw, e.forecastKw]),
  ].filter((v): v is number => v !== null);
  const startUtc = buckets.length > 0 ? buckets[0].bucketStartUtc : 0;
  const endUtc = buckets.length > 0 ? buckets[buckets.length - 1].bucketStartUtc + 3600 : 3600;
  const s = makeScale(startUtc, endUtc, vals);
  const mid = (bStart: number): number => Math.max(startUtc, Math.min(endUtc, bStart + 1800));
  const exceedances: TraceMarker[] = trace.exceedances
    .filter((e) => e.tsUtc >= startUtc && e.tsUtc <= endUtc)
    .map((e) => ({
      key: `hexc-${e.tsUtc}`, x: s.xOf(e.tsUtc), y: s.yOf(e.actualKw),
      tooltip: excTooltip(e.tsUtc, e.actualKw, e.forecastKw, e.shortfallKw, timeZone),
    }));
  const axisWindow: AxisWindow = endUtc - startUtc > 86400 ? "7d" : "24h";
  return {
    hasData: vals.length > 0,
    bandPaths: bandPaths(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMinKw, b.actualMaxKw] as const), s),
    actualPath: linePath(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMaxKw] as const), s),
    forecastPath: linePath(buckets.map((b) => [mid(b.bucketStartUtc), b.forecastAtMaxActualKw] as const), s),
    baselinePath: "", exceedances, ...buildAxes(s, axisWindow, timeZone),
  };
}

export function buildTraceChartModel(
  trace: ModelsTrace, viewMode: TraceViewMode, timeZone?: string,
): TraceChartModel {
  return viewMode === "detail" ? buildDetailModel(trace, timeZone) : buildHourlyModel(trace, timeZone);
}
