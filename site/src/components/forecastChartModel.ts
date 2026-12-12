/**
 * Pure SVG geometry and time-window projection for `ForecastVsActualChart`.
 *
 * User docs:
 *   Call `buildChartModel(series, timeline, horizonSeconds, asOfUtc, window)`
 *   to project 5-minute (`24h`) or hourly-envelope (`7d`/`30d`) forecast vs.
 *   actual data, 5-minute exceedance markers, and forecaster switch lines into
 *   SVG coordinates.
 *
 * Maintainer docs:
 *   Depends only on `../data/timeFormat` and `../data/types`. Keeps SVG math
 *   pure and side-effect free so React rendering stays declarative and concise.
 */
import { formatLocalAxisLabel, formatLocalDateTime, type AxisWindow } from "../data/timeFormat";
import type { ActiveForecasterTimelineEntry, ActiveModelSeriesPayload } from "../data/types";

export const CHART_W = 760;
export const CHART_H = 260;
export const PAD_L = 62;
export const PAD_R = 16;
export const PAD_T = 22;
export const PAD_B = 34;

export interface ChartMarker { readonly key: string; readonly x: number; readonly y: number; readonly tooltip: string; }
export interface SwitchMarker { readonly key: string; readonly x: number; readonly label: string; readonly tooltip: string; }
export interface AxisTick { readonly pos: number; readonly label: string; }
export interface ChartModel {
  readonly hasData: boolean;
  readonly bandPaths: readonly string[];
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly exceedances: readonly ChartMarker[];
  readonly switches: readonly SwitchMarker[];
  readonly yTicks: readonly AxisTick[];
  readonly xTicks: readonly AxisTick[];
}

interface Scale {
  readonly startUtc: number;
  readonly endUtc: number;
  readonly minY: number;
  readonly maxY: number;
  readonly xOf: (ts: number) => number;
  readonly yOf: (val: number) => number;
}

const WINDOW_SECS: Readonly<Record<AxisWindow, number>> = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400 };

function makeScale(startUtc: number, endUtc: number, vals: readonly number[]): Scale {
  const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
  const rawMax = vals.length > 0 ? Math.max(...vals) : 1;
  const pad = Math.max(1, (rawMax - rawMin) * 0.08);
  const minY = rawMin >= 0 ? Math.max(0, rawMin - pad) : rawMin - pad;
  const maxY = rawMax + pad;
  const spanX = Math.max(1, endUtc - startUtc);
  const spanY = Math.max(1e-6, maxY - minY);
  const plotW = CHART_W - PAD_L - PAD_R;
  const plotH = CHART_H - PAD_T - PAD_B;
  return {
    startUtc, endUtc, minY, maxY,
    xOf: (ts) => PAD_L + Math.max(0, Math.min(1, (ts - startUtc) / spanX)) * plotW,
    yOf: (v) => PAD_T + plotH - Math.max(0, Math.min(1, (v - minY) / spanY)) * plotH,
  };
}

function buildLinePath(pts: readonly (readonly [number, number | null])[], s: Scale): string {
  const segs: string[] = [];
  let open = false;
  for (const [ts, val] of pts) {
    if (val === null) { open = false; continue; }
    segs.push(`${open ? "L" : "M"} ${s.xOf(ts).toFixed(1)} ${s.yOf(val).toFixed(1)}`);
    open = true;
  }
  return segs.join(" ");
}

function buildBandPaths(pts: readonly (readonly [number, number | null, number | null])[], s: Scale): readonly string[] {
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
  s: Scale, window: AxisWindow, timeZone?: string,
): { readonly yTicks: readonly AxisTick[]; readonly xTicks: readonly AxisTick[] } {
  const yTicks = [0, 1, 2, 3].map((i) => {
    const val = s.minY + ((s.maxY - s.minY) * i) / 3;
    return { pos: s.yOf(val), label: formatKwTick(val) };
  });
  const xTicks = [0, 1, 2, 3, 4].map((i) => {
    const ts = Math.round(s.startUtc + ((s.endUtc - s.startUtc) * i) / 4);
    return { pos: s.xOf(ts), label: formatLocalAxisLabel(ts, window, timeZone) };
  });
  return { yTicks, xTicks };
}

function buildSwitches(
  timeline: readonly ActiveForecasterTimelineEntry[], horizonSeconds: number, s: Scale, timeZone?: string,
): readonly SwitchMarker[] {
  return timeline
    .slice(1)
    .map((entry) => ({ entry, switchTs: entry.effectiveFromUtc + horizonSeconds }))
    .filter(({ switchTs }) => switchTs >= s.startUtc && switchTs <= s.endUtc)
    .map(({ entry, switchTs }) => ({
      key: `${entry.effectiveFromUtc}-${entry.forecasterId}`, x: s.xOf(switchTs), label: entry.forecasterId,
      tooltip: `Switch to ${entry.forecasterId} at ${formatLocalDateTime(switchTs, timeZone)} (effective ${formatLocalDateTime(entry.effectiveFromUtc, timeZone)})`,
    }));
}

function exceedanceTooltip(
  ts: number, actual: number, forecast: number, shortfall: number, fcId: string | null, timeZone?: string,
): string {
  return `${formatLocalDateTime(ts, timeZone)} · Actual ${actual.toFixed(1)} kW > Forecast ${forecast.toFixed(1)} kW (shortfall ${shortfall.toFixed(1)} kW · ${fcId ?? "unknown"})`;
}

function build24hModel(
  series: ActiveModelSeriesPayload, timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number, startUtc: number, asOfUtc: number, timeZone?: string,
): ChartModel {
  const pts = series.detail24h.filter((p) => p.tsUtc >= startUtc && p.tsUtc <= asOfUtc);
  const vals = pts.flatMap((p) => [p.actualKw, p.forecastKw]).filter((v): v is number => v !== null);
  const s = makeScale(startUtc, asOfUtc, vals);
  const exceedances: ChartMarker[] = pts
    .filter((p) => p.isExceedance && p.actualKw !== null && p.forecastKw !== null)
    .map((p) => ({
      key: `exc-${p.tsUtc}`, x: s.xOf(p.tsUtc), y: s.yOf(p.actualKw as number),
      tooltip: exceedanceTooltip(p.tsUtc, p.actualKw as number, p.forecastKw as number, (p.actualKw as number) - (p.forecastKw as number), p.forecasterId, timeZone),
    }));
  return {
    hasData: vals.length > 0, bandPaths: [],
    actualPath: buildLinePath(pts.map((p) => [p.tsUtc, p.actualKw] as const), s),
    forecastPath: buildLinePath(pts.map((p) => [p.tsUtc, p.forecastKw] as const), s),
    exceedances, switches: buildSwitches(timeline, horizonSeconds, s, timeZone), ...buildAxes(s, "24h", timeZone),
  };
}

function buildEnvelopeModel(
  series: ActiveModelSeriesPayload, timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number, startUtc: number, asOfUtc: number, window: AxisWindow, timeZone?: string,
): ChartModel {
  const buckets = series.hourly30d.filter((b) => b.bucketStartUtc + 3600 >= startUtc && b.bucketStartUtc <= asOfUtc);
  const excs = series.exceedances30d.filter((e) => e.tsUtc >= startUtc && e.tsUtc <= asOfUtc);
  const vals = [
    ...buckets.flatMap((b) => [b.actualMinKw, b.actualMaxKw, b.forecastAtMaxActualKw]),
    ...excs.flatMap((e) => [e.actualKw, e.forecastKw]),
  ].filter((v): v is number => v !== null);
  const s = makeScale(startUtc, asOfUtc, vals);
  const mid = (bStart: number): number => Math.max(startUtc, Math.min(asOfUtc, bStart + 1800));
  const exceedances: ChartMarker[] = excs.map((e) => ({
    key: `exc-${e.tsUtc}`, x: s.xOf(e.tsUtc), y: s.yOf(e.actualKw),
    tooltip: exceedanceTooltip(e.tsUtc, e.actualKw, e.forecastKw, e.shortfallKw, e.forecasterId, timeZone),
  }));
  return {
    hasData: vals.length > 0,
    bandPaths: buildBandPaths(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMinKw, b.actualMaxKw] as const), s),
    actualPath: buildLinePath(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMaxKw] as const), s),
    forecastPath: buildLinePath(buckets.map((b) => [mid(b.bucketStartUtc), b.forecastAtMaxActualKw] as const), s),
    exceedances, switches: buildSwitches(timeline, horizonSeconds, s, timeZone), ...buildAxes(s, window, timeZone),
  };
}

export function buildChartModel(
  series: ActiveModelSeriesPayload, timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number, asOfUtc: number, window: AxisWindow, timeZone?: string,
): ChartModel {
  const startUtc = asOfUtc - WINDOW_SECS[window];
  return window === "24h"
    ? build24hModel(series, timeline, horizonSeconds, startUtc, asOfUtc, timeZone)
    : buildEnvelopeModel(series, timeline, horizonSeconds, startUtc, asOfUtc, window, timeZone);
}
