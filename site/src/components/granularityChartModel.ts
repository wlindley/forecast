import type { GranularityTraceGrid, GranularityWindowKey } from "../data/granularityTypes";

export type OverlayScale = "p50" | "zscore" | "raw";
export type OverlayAlign = "utc" | "local";

export interface OverlaySeriesInput {
  readonly label: string;
  readonly timezone: string;
  readonly p50Kw: number | null;
  readonly values: readonly (number | null)[];
}

export interface AlignedPoint {
  readonly xEpoch: number;
  readonly y: number | null;
  readonly breakBefore: boolean;
}

export interface OverlayChartModel {
  readonly xMin: number;
  readonly xMax: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly y2Min: number;
  readonly y2Max: number;
  readonly refPoints: readonly AlignedPoint[];
  readonly tgtPoints: readonly AlignedPoint[];
  readonly notes: readonly string[];
}

function localWallEpoch(fmt: Intl.DateTimeFormat, tsSec: number): number {
  const parts: Record<string, string> = {};
  for (const p of fmt.formatToParts(new Date(tsSec * 1000))) parts[p.type] = p.value;
  return Date.UTC(
    Number(parts.year), Number(parts.month) - 1, Number(parts.day),
    Number(parts.hour), Number(parts.minute), Number(parts.second),
  ) / 1000;
}

function makeFormatter(tz: string): Intl.DateTimeFormat {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: tz || "UTC", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
  });
}

function medianPositive(vals: readonly (number | null)[]): number | null {
  const nums = vals.filter((v): v is number => v !== null && Number.isFinite(v)).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  const mid = Math.floor(nums.length / 2);
  const med = nums.length % 2 === 1 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
  return med > 0 ? med : null;
}

function scaleSeries(input: OverlaySeriesInput, slice: readonly (number | null)[], scale: OverlayScale): {
  readonly ys: readonly (number | null)[];
  readonly note: string | null;
} {
  if (scale === "raw") return { ys: slice, note: null };
  if (scale === "zscore") {
    const nums = slice.filter((v): v is number => v !== null && Number.isFinite(v));
    if (nums.length === 0) return { ys: slice.map(() => null), note: `${input.label}: no points` };
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const std = Math.sqrt(nums.reduce((a, v) => a + (v - mean) * (v - mean), 0) / nums.length);
    if (std <= 0) return { ys: slice.map(() => null), note: `${input.label}: constant series` };
    return { ys: slice.map((v) => (v === null ? null : (v - mean) / std)), note: null };
  }
  const denom = input.p50Kw !== null && input.p50Kw > 0 ? input.p50Kw : medianPositive(slice);
  if (denom === null) return { ys: slice.map(() => null), note: `${input.label}: p50 ≤ 0 (cannot divide by p50)` };
  return { ys: slice.map((v) => (v === null ? null : v / denom)), note: null };
}

function alignPoints(
  startUtc: number, stepSeconds: number, ys: readonly (number | null)[], tz: string, align: OverlayAlign,
): readonly AlignedPoint[] {
  const fmt = align === "local" ? makeFormatter(tz) : null;
  const out: AlignedPoint[] = [];
  let prevX: number | null = null;
  for (let i = 0; i < ys.length; i += 1) {
    const ts = startUtc + i * stepSeconds;
    const xEpoch = fmt ? localWallEpoch(fmt, ts) : ts;
    const breakBefore = prevX !== null && xEpoch <= prevX;
    out.push({ xEpoch, y: ys[i] ?? null, breakBefore });
    prevX = xEpoch;
  }
  return out;
}

function paddedBounds(vals: readonly number[]): readonly [number, number] {
  if (vals.length === 0) return [0, 1];
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = (hi - lo) * 0.08 || Math.abs(lo) * 0.1 || 0.5;
  return [lo - pad, hi + pad];
}

function alignSeriesSlice(
  inp: OverlaySeriesInput | null,
  offset: number,
  wanted: number,
  sliceStart: number,
  stepSeconds: number,
  scale: OverlayScale,
  align: OverlayAlign,
  notes: string[],
): readonly AlignedPoint[] {
  if (!inp) return [];
  const slice = inp.values.slice(offset, offset + wanted);
  const scaled = scaleSeries(inp, slice, scale);
  if (scaled.note) notes.push(scaled.note);
  return alignPoints(sliceStart, stepSeconds, scaled.ys, inp.timezone, align);
}

export function buildOverlayChartModel(
  grid: GranularityTraceGrid,
  windowKey: GranularityWindowKey,
  ref: OverlaySeriesInput | null,
  tgt: OverlaySeriesInput | null,
  scale: OverlayScale,
  align: OverlayAlign,
): OverlayChartModel {
  const wanted = windowKey === "7d" ? Math.min(grid.count, Math.round((7 * 86400) / grid.stepSeconds)) : grid.count;
  const offset = Math.max(0, grid.count - wanted);
  const sliceStart = grid.startUtc + offset * grid.stepSeconds;
  const notes: string[] = [];
  const refPoints = alignSeriesSlice(ref, offset, wanted, sliceStart, grid.stepSeconds, scale, align, notes);
  const tgtPoints = alignSeriesSlice(tgt, offset, wanted, sliceStart, grid.stepSeconds, scale, align, notes);
  const allX = [...refPoints, ...tgtPoints].map((p) => p.xEpoch);
  const xMin = allX.length ? Math.min(...allX) : sliceStart;
  const xMax = allX.length ? Math.max(...allX) : sliceStart + wanted * grid.stepSeconds;
  const refY = refPoints.map((p) => p.y).filter((v): v is number => v !== null);
  const tgtY = tgtPoints.map((p) => p.y).filter((v): v is number => v !== null);
  if (scale === "raw") {
    const [yMin, yMax] = paddedBounds(refY);
    const [y2Min, y2Max] = paddedBounds(tgtY);
    return { xMin, xMax, yMin, yMax, y2Min, y2Max, refPoints, tgtPoints, notes };
  }
  const [yMin, yMax] = paddedBounds([...refY, ...tgtY]);
  return { xMin, xMax, yMin, yMax, y2Min: yMin, y2Max: yMax, refPoints, tgtPoints, notes };
}

export function buildSvgPath(
  points: readonly AlignedPoint[], xAt: (x: number) => number, yAt: (y: number) => number,
): string {
  const segs: string[] = [];
  let penDown = false;
  for (const pt of points) {
    if (pt.y === null) { penDown = false; continue; }
    const cmd = !penDown || pt.breakBefore ? "M" : "L";
    segs.push(`${cmd}${xAt(pt.xEpoch).toFixed(1)},${yAt(pt.y).toFixed(1)}`);
    penDown = true;
  }
  return segs.join(" ");
}
