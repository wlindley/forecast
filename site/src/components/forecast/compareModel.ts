import type { ModelsLeaderboardEntry, ModelsTrace } from "../../data/types";
import { computeSlotPinball } from "../pinballDiagnostics";
import { pickPowerScale, type PowerScale } from "./formatters";

export interface ComparePoint {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly forecastAKw: number | null;
  readonly forecastBKw: number | null;
  readonly breachA: boolean;
  readonly breachB: boolean;
  readonly pinballAKw: number | null;
  readonly pinballBKw: number | null;
}

export interface ModelCompareData {
  readonly points: readonly ComparePoint[];
  readonly scale: PowerScale;
  readonly isDetail: boolean;
  readonly breachesA: number;
  readonly breachesB: number;
  readonly meanPinballAKw: number | null;
  readonly meanPinballBKw: number | null;
}

interface RawSlot {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly forecastKw: number | null;
  readonly isBreach: boolean;
}

function extractTraceSlots(trace: ModelsTrace | null, useDetail: boolean): readonly RawSlot[] {
  if (!trace) return [];
  if (useDetail && trace.detailTail.length > 0) {
    return trace.detailTail.map((p) => ({
      tsUtc: p.tsUtc, actualKw: p.actualKw, forecastKw: p.forecastKw, isBreach: p.isExceedance,
    }));
  }
  const half = Math.round((trace.bucketSeconds ?? 3600) / 2);
  return trace.hourly.map((b) => ({
    tsUtc: b.bucketStartUtc + half, actualKw: b.actualMaxKw,
    forecastKw: b.forecastAtMaxActualKw, isBreach: b.exceedanceCount > 0,
  }));
}

function meanNonNull(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  return valid.length === 0 ? null : valid.reduce((a, b) => a + b, 0) / valid.length;
}

function buildComparePoint(tsUtc: number, a: RawSlot | undefined, b: RawSlot | undefined, tau: number): ComparePoint {
  const actualKw = a?.actualKw ?? b?.actualKw ?? null;
  const forecastAKw = a?.forecastKw ?? null;
  const forecastBKw = b?.forecastKw ?? null;
  return {
    tsUtc,
    actualKw,
    forecastAKw,
    forecastBKw,
    breachA: Boolean(a?.isBreach || (actualKw !== null && forecastAKw !== null && actualKw > forecastAKw)),
    breachB: Boolean(b?.isBreach || (actualKw !== null && forecastBKw !== null && actualKw > forecastBKw)),
    pinballAKw: actualKw !== null && forecastAKw !== null ? computeSlotPinball(actualKw, forecastAKw, tau).total : null,
    pinballBKw: actualKw !== null && forecastBKw !== null ? computeSlotPinball(actualKw, forecastBKw, tau).total : null,
  };
}

export function buildModelCompareData(
  traceA: ModelsTrace | null,
  traceB: ModelsTrace | null,
  tau: number,
): ModelCompareData {
  const isDetail = Boolean(traceA && traceA.detailTail.length > 0 && (!traceB || traceB.detailTail.length > 0))
    || Boolean(!traceA && traceB && traceB.detailTail.length > 0);
  const mapA = new Map<number, RawSlot>(extractTraceSlots(traceA, isDetail).map((s) => [s.tsUtc, s]));
  const mapB = new Map<number, RawSlot>(extractTraceSlots(traceB, isDetail).map((s) => [s.tsUtc, s]));
  const allTs = [...new Set([...mapA.keys(), ...mapB.keys()])].sort((a, b) => a - b);
  const points = allTs.map((ts) => buildComparePoint(ts, mapA.get(ts), mapB.get(ts), tau));
  const allVals = points.flatMap((p) => [p.actualKw, p.forecastAKw, p.forecastBKw]);
  return {
    points,
    scale: pickPowerScale(allVals),
    isDetail,
    breachesA: points.filter((p) => p.breachA).length,
    breachesB: points.filter((p) => p.breachB).length,
    meanPinballAKw: meanNonNull(points.map((p) => p.pinballAKw)),
    meanPinballBKw: meanNonNull(points.map((p) => p.pinballBKw)),
  };
}

export function resolveCompareSeriesIds(
  traces: readonly ModelsTrace[],
  leaderboard: readonly ModelsLeaderboardEntry[],
  modelA: string | null,
  modelB: string | null,
): readonly string[] {
  const fromA = new Set(traces.filter((t) => t.modelAlias === modelA).map((t) => t.seriesId));
  const fromB = new Set(traces.filter((t) => t.modelAlias === modelB).map((t) => t.seriesId));
  const shared = [...fromA].filter((id) => fromB.has(id)).sort((a, b) => a.localeCompare(b));
  if (shared.length > 0) return shared;
  const anyTraced = [...new Set([...fromA, ...fromB])].sort((a, b) => a.localeCompare(b));
  if (anyTraced.length > 0) return anyTraced;
  return [...new Set(leaderboard.map((e) => e.seriesId))].sort((a, b) => a.localeCompare(b));
}

export function resolveCompareSeriesId(
  querySeries: string | undefined,
  availableIds: readonly string[],
): string | null {
  if (availableIds.length === 0) return null;
  return querySeries && availableIds.includes(querySeries) ? querySeries : availableIds[0];
}
