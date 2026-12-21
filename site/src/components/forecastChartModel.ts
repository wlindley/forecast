import { formatLocalAxisLabel, formatLocalDateTime, type AxisWindow } from "../data/timeFormat";
import type { ActiveForecasterTimelineEntry, ActiveModelForwardOutlook, ActiveModelSeriesPayload } from "../data/types";
import { computeNiceTicks, seriesColorForIndex } from "./modelsTraceModel";

export const CHART_W = 760;
export const CHART_H = 260;
export const PAD_L = 62;
export const PAD_R = 16;
export const PAD_T = 22;
export const PAD_B = 34;

export interface SwitchMarker { readonly key: string; readonly x: number; readonly label: string; readonly tooltip: string; }
export interface AxisTick { readonly pos: number; readonly label: string; }
export interface ChartModel {
  readonly hasData: boolean;
  readonly startUtc: number;
  readonly endUtc: number;
  readonly bandPaths: readonly string[];
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly outlookPath: string;
  readonly hasForwardOutlook: boolean;
  readonly nowX: number | null;
  readonly switches: readonly SwitchMarker[];
  readonly yTicks: readonly AxisTick[];
  readonly xTicks: readonly AxisTick[];
}

export interface ActiveOverlayCurve {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly color: string;
  readonly actualPath: string;
  readonly forecastPath: string;
  readonly outlookPath: string;
  readonly peakAbsActualKw: number | null;
}

export interface ActiveOverlayChartModel {
  readonly hasData: boolean;
  readonly startUtc: number;
  readonly endUtc: number;
  readonly curves: readonly ActiveOverlayCurve[];
  readonly peakRefY: number | null;
  readonly hasForwardOutlook: boolean;
  readonly nowX: number | null;
  readonly switches: readonly SwitchMarker[];
  readonly yTicks: readonly AxisTick[];
  readonly xTicks: readonly AxisTick[];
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

const WINDOW_SECS: Readonly<Record<AxisWindow, number>> = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400 };

function makeScale(startUtc: number, endUtc: number, vals: readonly number[]): Scale {
  const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
  const rawMax = vals.length > 0 ? Math.max(...vals) : 1;
  const yTickVals = computeNiceTicks(rawMin, rawMax, 6);
  const minY = yTickVals[0];
  const maxY = yTickVals[yTickVals.length - 1];
  const spanX = Math.max(1, endUtc - startUtc);
  const spanY = Math.max(1e-6, maxY - minY);
  const plotW = CHART_W - PAD_L - PAD_R;
  const plotH = CHART_H - PAD_T - PAD_B;
  return {
    startUtc, endUtc, minY, maxY, yTickVals,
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
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `${Number((v / 1_000_000).toFixed(2))}M`;
  if (abs >= 1000) return `${Number((v / 1000).toFixed(2))}k`;
  return Number.isInteger(v) || abs >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function buildAxes(
  s: Scale, window: AxisWindow, timeZone?: string, formatY: (v: number) => string = formatKwTick,
): { readonly yTicks: readonly AxisTick[]; readonly xTicks: readonly AxisTick[] } {
  const yTicks = s.yTickVals.map((val) => ({ pos: s.yOf(val), label: formatY(val) }));
  const xTicks = [0, 1, 2, 3, 4].map((i) => {
    const ts = Math.round(s.startUtc + ((s.endUtc - s.startUtc) * i) / 4);
    const label = window === "24h" && (i === 0 || i === 4)
      ? `${formatLocalAxisLabel(ts, "7d", timeZone)} ${formatLocalAxisLabel(ts, "24h", timeZone)}`
      : formatLocalAxisLabel(ts, window, timeZone);
    return { pos: s.xOf(ts), label };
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

function extractOutlookPoints(outlook: ActiveModelForwardOutlook | null | undefined): readonly (readonly [number, number])[] {
  if (!outlook) return [];
  if (outlook.points.length > 0) return outlook.points.map((p) => [p.tsUtc, p.forecastKw] as const);
  const half = Math.round((outlook.resolutionSeconds || 3600) / 2);
  return outlook.buckets.map((b) => [b.bucketStartUtc + half, b.forecastMaxKw] as const);
}

function resolveEndUtc(
  seriesList: readonly ActiveModelSeriesPayload[], asOfUtc: number, showForward: boolean,
): { readonly endUtc: number; readonly hasForward: boolean } {
  if (!showForward) return { endUtc: asOfUtc, hasForward: false };
  let maxEnd = asOfUtc;
  let hasForward = false;
  for (const s of seriesList) {
    const pts = extractOutlookPoints(s.forwardOutlook);
    if (pts.length > 0) {
      hasForward = true;
      maxEnd = Math.max(maxEnd, s.forwardOutlook?.endUtc ?? pts[pts.length - 1][0]);
    }
  }
  return { endUtc: maxEnd, hasForward };
}

export function buildChartModel(
  series: ActiveModelSeriesPayload, timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number, asOfUtc: number, window: AxisWindow, timeZone?: string, showForward = false,
): ChartModel {
  const startUtc = asOfUtc - WINDOW_SECS[window];
  const { endUtc, hasForward } = resolveEndUtc([series], asOfUtc, showForward);
  const outlookPts = hasForward ? extractOutlookPoints(series.forwardOutlook) : [];
  const outlookVals = outlookPts.map(([, v]) => v);
  if (window === "24h" && series.detail24h.length > 0) {
    const pts = series.detail24h.filter((p) => p.tsUtc >= startUtc && p.tsUtc <= asOfUtc);
    const vals = [...pts.flatMap((p) => [p.actualKw, p.forecastKw]).filter((v): v is number => v !== null), ...outlookVals];
    const s = makeScale(startUtc, endUtc, vals);
    return {
      hasData: vals.length > 0, startUtc, endUtc, bandPaths: [],
      actualPath: buildLinePath(pts.map((p) => [p.tsUtc, p.actualKw] as const), s),
      forecastPath: buildLinePath(pts.map((p) => [p.tsUtc, p.forecastKw] as const), s),
      outlookPath: buildLinePath(outlookPts, s),
      hasForwardOutlook: hasForward, nowX: hasForward ? s.xOf(asOfUtc) : null,
      switches: buildSwitches(timeline, horizonSeconds, s, timeZone), ...buildAxes(s, "24h", timeZone),
    };
  }
  const bucketSec = series.bucketSeconds ?? 3600;
  const half = Math.round(bucketSec / 2);
  const buckets = series.hourly30d.filter((b) => b.bucketStartUtc + bucketSec >= startUtc && b.bucketStartUtc <= asOfUtc);
  const vals = [
    ...buckets.flatMap((b) => [b.actualMinKw, b.actualMaxKw, b.forecastAtMaxActualKw]).filter((v): v is number => v !== null),
    ...outlookVals,
  ];
  const s = makeScale(startUtc, endUtc, vals);
  const mid = (bStart: number): number => Math.max(startUtc, Math.min(asOfUtc, bStart + half));
  return {
    hasData: vals.length > 0, startUtc, endUtc,
    bandPaths: buildBandPaths(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMinKw, b.actualMaxKw] as const), s),
    actualPath: buildLinePath(buckets.map((b) => [mid(b.bucketStartUtc), b.actualMaxKw] as const), s),
    forecastPath: buildLinePath(buckets.map((b) => [mid(b.bucketStartUtc), b.forecastAtMaxActualKw] as const), s),
    outlookPath: buildLinePath(outlookPts, s),
    hasForwardOutlook: hasForward, nowX: hasForward ? s.xOf(asOfUtc) : null,
    switches: buildSwitches(timeline, horizonSeconds, s, timeZone), ...buildAxes(s, window, timeZone),
  };
}

function peakAbsActualForSeries(series: ActiveModelSeriesPayload, window: AxisWindow, startUtc: number, asOfUtc: number): number | null {
  let maxAbs = 0;
  if (window === "24h" && series.detail24h.length > 0) {
    for (const p of series.detail24h) {
      if (p.tsUtc >= startUtc && p.tsUtc <= asOfUtc && p.actualKw !== null) maxAbs = Math.max(maxAbs, Math.abs(p.actualKw));
    }
  } else {
    const bucketSec = series.bucketSeconds ?? 3600;
    for (const b of series.hourly30d) {
      if (b.bucketStartUtc + bucketSec < startUtc || b.bucketStartUtc > asOfUtc) continue;
      if (b.actualMaxKw !== null) maxAbs = Math.max(maxAbs, Math.abs(b.actualMaxKw));
      if (b.actualMinKw !== null) maxAbs = Math.max(maxAbs, Math.abs(b.actualMinKw));
    }
  }
  return maxAbs > 0 ? maxAbs : null;
}

export function buildActiveOverlayChartModel(
  seriesList: readonly ActiveModelSeriesPayload[], allSeriesIds: readonly string[],
  timeline: readonly ActiveForecasterTimelineEntry[], horizonSeconds: number,
  asOfUtc: number, window: AxisWindow, timeZone?: string, showForward = false,
): ActiveOverlayChartModel {
  const startUtc = asOfUtc - WINDOW_SECS[window];
  const { endUtc, hasForward } = resolveEndUtc(seriesList, asOfUtc, showForward);
  const allPctVals: number[] = [];
  const prepared = seriesList.map((series) => {
    const idx = Math.max(0, allSeriesIds.indexOf(series.seriesId));
    const peak = peakAbsActualForSeries(series, window, startUtc, asOfUtc);
    const toPct = (v: number | null): number | null => (v === null || peak === null ? null : (v / peak) * 100);
    const useDetail = window === "24h" && series.detail24h.length > 0;
    const bucketSec = series.bucketSeconds ?? 3600;
    const half = Math.round(bucketSec / 2);
    const actualPts: (readonly [number, number | null])[] = useDetail
      ? series.detail24h.filter((p) => p.tsUtc >= startUtc && p.tsUtc <= asOfUtc).map((p) => [p.tsUtc, toPct(p.actualKw)] as const)
      : series.hourly30d.filter((b) => b.bucketStartUtc + bucketSec >= startUtc && b.bucketStartUtc <= asOfUtc)
        .map((b) => [Math.max(startUtc, Math.min(asOfUtc, b.bucketStartUtc + half)), toPct(b.actualMaxKw)] as const);
    const forecastPts: (readonly [number, number | null])[] = useDetail
      ? series.detail24h.filter((p) => p.tsUtc >= startUtc && p.tsUtc <= asOfUtc).map((p) => [p.tsUtc, toPct(p.forecastKw)] as const)
      : series.hourly30d.filter((b) => b.bucketStartUtc + bucketSec >= startUtc && b.bucketStartUtc <= asOfUtc)
        .map((b) => [Math.max(startUtc, Math.min(asOfUtc, b.bucketStartUtc + half)), toPct(b.forecastAtMaxActualKw)] as const);
    const outlookPts = hasForward ? extractOutlookPoints(series.forwardOutlook).map(([ts, v]) => [ts, toPct(v)] as const) : [];
    for (const [, v] of [...actualPts, ...forecastPts, ...outlookPts]) {
      if (v !== null) allPctVals.push(v);
    }
    return { series, color: seriesColorForIndex(idx), peak, actualPts, forecastPts, outlookPts };
  });
  const s = makeScale(startUtc, endUtc, allPctVals);
  return {
    hasData: allPctVals.length > 0, startUtc, endUtc,
    curves: prepared.map((p) => ({
      seriesId: p.series.seriesId, shortLabel: p.series.shortLabel, color: p.color,
      actualPath: buildLinePath(p.actualPts, s), forecastPath: buildLinePath(p.forecastPts, s),
      outlookPath: buildLinePath(p.outlookPts, s), peakAbsActualKw: p.peak,
    })),
    peakRefY: s.minY <= 100 && s.maxY >= 100 ? s.yOf(100) : null,
    hasForwardOutlook: hasForward, nowX: hasForward ? s.xOf(asOfUtc) : null,
    switches: buildSwitches(timeline, horizonSeconds, s, timeZone),
    ...buildAxes(s, window, timeZone, (v) => `${Math.round(v)}%`),
  };
}
