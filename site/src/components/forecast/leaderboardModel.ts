import type {
  ModelsKind,
  ModelsLatestRun,
  ModelsLeaderboardEntry,
  ModelsMonteCarloSummary,
  ModelsSavedArtifact,
} from "../../data/types";
import { DEFAULT_SORT_DIR, shortSeriesLabel, type LeaderboardSortKey, type SortDirection } from "../modelsLeaderboard";

export type ForecastSortKey = LeaderboardSortKey | "overForecastPct" | "maxExceedancePct";

export const FORECAST_DEFAULT_SORT_DIR: Readonly<Record<ForecastSortKey, SortDirection>> = {
  ...DEFAULT_SORT_DIR,
  overForecastPct: "asc",
  maxExceedancePct: "asc",
};

export interface ForecastSeriesBreakdown {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly coveragePct: number | null;
  readonly normalizedPinballPct: number | null;
  readonly meanPinballKw: number | null;
  readonly overForecastPct: number | null;
  readonly maxExceedancePct: number | null;
  readonly exceedanceLossSharePct: number | null;
  readonly exceedanceCount: number;
  readonly evaluatedSlots: number;
  readonly abstainedSlots: number;
  readonly totalSlots: number;
}

export interface ForecastModelRow {
  readonly modelAlias: string;
  readonly modelName: string;
  readonly modelVersion: string;
  readonly modelKind: ModelsKind;
  readonly normalizedPinballPct: number | null;
  readonly pinballSkillScore: number | null;
  readonly coveragePct: number | null;
  readonly overForecastPct: number | null;
  readonly maxExceedancePct: number | null;
  readonly exceedanceLossSharePct: number | null;
  readonly exceedanceCount: number;
  readonly evaluatedSlots: number;
  readonly abstainedSlots: number;
  readonly totalSlots: number;
  readonly abstentionRatePct: number | null;
  readonly fitSeconds: number;
  readonly predictSeconds: number;
  readonly runtimeSeconds: number;
  readonly seriesBreakdown: readonly ForecastSeriesBreakdown[];
  readonly savedArtifacts: readonly ModelsSavedArtifact[];
  readonly monteCarlo: ModelsMonteCarloSummary | null;
  readonly isActiveChampion: boolean;
  readonly isWarmup: boolean;
  readonly isStale: boolean;
  readonly staleReason: string | null;
}

function meanOf(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  return valid.length === 0 ? null : valid.reduce((acc, v) => acc + v, 0) / valid.length;
}

function maxOf(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  return valid.length === 0 ? null : Math.max(...valid);
}

function geoMeanOf(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v) && v >= 0);
  if (valid.length === 0) return null;
  if (valid.some((v) => v === 0)) return 0;
  return Math.exp(valid.reduce((acc, v) => acc + Math.log(v), 0) / valid.length);
}

function entryScaleKw(e: ModelsLeaderboardEntry): number | null {
  if (e.meanPinballKw === null || e.normalizedPinballPct === null) return null;
  if (!Number.isFinite(e.meanPinballKw) || !Number.isFinite(e.normalizedPinballPct)) return null;
  if (e.meanPinballKw <= 0 || e.normalizedPinballPct <= 0) return null;
  return e.meanPinballKw / (e.normalizedPinballPct / 100);
}

function entryOverForecastPct(e: ModelsLeaderboardEntry): number | null {
  const scale = entryScaleKw(e);
  if (scale === null || e.meanExcessKw === null || !Number.isFinite(e.meanExcessKw)) return null;
  return (e.meanExcessKw / scale) * 100;
}

function entryMaxExceedancePct(e: ModelsLeaderboardEntry): number | null {
  const scale = entryScaleKw(e);
  if (scale === null || e.maxShortfallKw === null || !Number.isFinite(e.maxShortfallKw)) return null;
  return (e.maxShortfallKw / scale) * 100;
}

function entryExceedanceLossSharePct(e: ModelsLeaderboardEntry): number | null {
  if (e.meanPinballKw === null || e.meanShortfallKw === null) return null;
  if (!Number.isFinite(e.meanPinballKw) || !Number.isFinite(e.meanShortfallKw) || e.meanPinballKw <= 0) return null;
  const pct = ((e.targetQuantile * e.meanShortfallKw) / e.meanPinballKw) * 100;
  return Math.max(0, Math.min(100, pct));
}

function equalWeightedBySeries(
  entries: readonly ModelsLeaderboardEntry[],
  pick: (e: ModelsLeaderboardEntry) => number | null,
  combine: (vals: readonly (number | null)[]) => number | null = meanOf,
): number | null {
  const bySeries = new Map<string, (number | null)[]>();
  for (const e of entries) {
    const list = bySeries.get(e.seriesId) ?? [];
    list.push(pick(e));
    bySeries.set(e.seriesId, list);
  }
  return combine([...bySeries.values()].map(meanOf));
}

function groupBreakdown(entries: readonly ModelsLeaderboardEntry[]): readonly ForecastSeriesBreakdown[] {
  const bySeries = new Map<string, ModelsLeaderboardEntry[]>();
  for (const e of entries) {
    const list = bySeries.get(e.seriesId) ?? [];
    list.push(e);
    bySeries.set(e.seriesId, list);
  }
  return [...bySeries.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([seriesId, items]) => ({
    seriesId, shortLabel: shortSeriesLabel(seriesId),
    coveragePct: meanOf(items.map((i) => i.coveragePct)),
    normalizedPinballPct: meanOf(items.map((i) => i.normalizedPinballPct)),
    meanPinballKw: meanOf(items.map((i) => i.meanPinballKw)),
    overForecastPct: meanOf(items.map(entryOverForecastPct)),
    maxExceedancePct: maxOf(items.map(entryMaxExceedancePct)),
    exceedanceLossSharePct: meanOf(items.map(entryExceedanceLossSharePct)),
    exceedanceCount: items.reduce((a, i) => a + i.exceedanceCount, 0),
    evaluatedSlots: items.reduce((a, i) => a + i.evaluatedSlots, 0),
    abstainedSlots: items.reduce((a, i) => a + i.abstainedSlots, 0),
    totalSlots: items.reduce((a, i) => a + i.totalSlots, 0),
  }));
}

function collectArtifacts(entries: readonly ModelsLeaderboardEntry[]): readonly ModelsSavedArtifact[] {
  const seen = new Set<string>();
  const out: ModelsSavedArtifact[] = [];
  for (const e of entries) {
    if (!e.savedArtifact || seen.has(e.savedArtifact.artifactId)) continue;
    seen.add(e.savedArtifact.artifactId);
    out.push(e.savedArtifact);
  }
  return out;
}

function aggregateMc(entries: readonly ModelsLeaderboardEntry[]): ModelsMonteCarloSummary | null {
  const mcs = entries.map((e) => e.monteCarlo).filter((m): m is ModelsMonteCarloSummary => m !== null);
  if (mcs.length === 0) return null;
  const trialCount = mcs.reduce((a, m) => a + m.trialCount, 0);
  const slaPassCount = mcs.reduce((a, m) => a + m.slaPassCount, 0);
  return {
    trialCount, slaTargetCoveragePct: mcs[0].slaTargetCoveragePct, slaPassCount,
    slaPassRatePct: trialCount > 0 ? (slaPassCount / trialCount) * 100 : 0,
    pinballP50Kw: meanOf(mcs.map((m) => m.pinballP50Kw)),
    pinballP95Kw: meanOf(mcs.map((m) => m.pinballP95Kw)),
    coverageP05Pct: meanOf(mcs.map((m) => m.coverageP05Pct)),
    coverageP50Pct: meanOf(mcs.map((m) => m.coverageP50Pct)),
  };
}

function detectStale(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun: ModelsLatestRun | undefined,
): { readonly isStale: boolean; readonly staleReason: string | null } {
  if (!latestRun) return { isStale: false, staleReason: null };
  if ((latestRun.failedModels ?? []).includes(entries[0].modelAlias)) {
    return { isStale: true, staleReason: `Failed in latest run (${latestRun.runId}); carried forward.` };
  }
  const mismatch = entries.find((e) =>
    (latestRun.subsetStartUtc != null && e.subsetStartUtc != null && e.subsetStartUtc !== latestRun.subsetStartUtc)
    || (latestRun.subsetEndUtc != null && e.subsetEndUtc != null && e.subsetEndUtc !== latestRun.subsetEndUtc));
  return mismatch
    ? { isStale: true, staleReason: `Evaluated on an earlier window than ${latestRun.runId}.` }
    : { isStale: false, staleReason: null };
}

function matchesChampion(entry: ModelsLeaderboardEntry, activeForecasterId: string | null): boolean {
  if (!activeForecasterId) return false;
  return entry.modelAlias === activeForecasterId
    || `${entry.modelName}@${entry.modelVersion}` === activeForecasterId
    || activeForecasterId.startsWith(`${entry.modelAlias}@`)
    || activeForecasterId.startsWith(`${entry.modelName}@`);
}

function buildRow(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun: ModelsLatestRun | undefined,
  activeForecasterId: string | null,
): ForecastModelRow {
  const first = entries[0];
  const fitSeconds = entries.reduce((a, e) => a + e.fitSeconds, 0);
  const predictSeconds = entries.reduce((a, e) => a + e.predictSeconds, 0);
  const evaluatedSlots = entries.reduce((a, e) => a + e.evaluatedSlots, 0);
  const coveragePct = equalWeightedBySeries(entries, (e) => e.coveragePct);
  const stale = detectStale(entries, latestRun);
  return {
    modelAlias: first.modelAlias, modelName: first.modelName, modelVersion: first.modelVersion, modelKind: first.modelKind,
    normalizedPinballPct: equalWeightedBySeries(entries, (e) => e.normalizedPinballPct, geoMeanOf),
    pinballSkillScore: equalWeightedBySeries(entries, (e) => e.pinballSkillScore),
    coveragePct,
    overForecastPct: equalWeightedBySeries(entries, entryOverForecastPct),
    maxExceedancePct: equalWeightedBySeries(entries, entryMaxExceedancePct, maxOf),
    exceedanceLossSharePct: equalWeightedBySeries(entries, entryExceedanceLossSharePct),
    exceedanceCount: entries.reduce((a, e) => a + e.exceedanceCount, 0), evaluatedSlots,
    abstainedSlots: entries.reduce((a, e) => a + e.abstainedSlots, 0),
    totalSlots: entries.reduce((a, e) => a + e.totalSlots, 0),
    abstentionRatePct: equalWeightedBySeries(entries, (e) => e.abstentionRatePct),
    fitSeconds, predictSeconds, runtimeSeconds: fitSeconds + predictSeconds,
    seriesBreakdown: groupBreakdown(entries), savedArtifacts: collectArtifacts(entries),
    monteCarlo: aggregateMc(entries), isActiveChampion: matchesChampion(first, activeForecasterId),
    isWarmup: evaluatedSlots === 0 || coveragePct === null, ...stale,
  };
}

export function buildForecastLeaderboard(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun: ModelsLatestRun | undefined,
  activeForecasterId: string | null,
): readonly ForecastModelRow[] {
  const byModel = new Map<string, ModelsLeaderboardEntry[]>();
  for (const e of entries) {
    const list = byModel.get(e.modelAlias) ?? [];
    list.push(e);
    byModel.set(e.modelAlias, list);
  }
  return [...byModel.values()].map((items) => buildRow(items, latestRun, activeForecasterId));
}

export function sortForecastLeaderboard(
  rows: readonly ForecastModelRow[],
  key: ForecastSortKey,
  direction: SortDirection,
): readonly ForecastModelRow[] {
  const factor = direction === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (va === null && vb === null) return a.modelAlias.localeCompare(b.modelAlias);
    if (va === null) return 1;
    if (vb === null) return -1;
    return va !== vb ? (va - vb) * factor : a.modelAlias.localeCompare(b.modelAlias);
  });
}

export function resolveComparePair(
  rows: readonly ForecastModelRow[],
  queryCmpA: string | undefined,
  queryCmpB: string | undefined,
  queryCmpLegacy: string | undefined,
): readonly [string | null, string | null] {
  if (rows.length === 0) return [null, null];
  const canonical = sortForecastLeaderboard(rows, "normalizedPinballPct", "asc");
  const valid = new Set(canonical.map((r) => r.modelAlias));
  const [legA, legB] = (queryCmpLegacy ?? "").split(",").map((s) => s.trim());
  const champ = canonical.find((r) => r.isActiveChampion) ?? canonical[0];
  const rawA = queryCmpA && valid.has(queryCmpA) ? queryCmpA : (legA && valid.has(legA) ? legA : champ.modelAlias);
  const fallbackB = canonical.find((r) => r.modelAlias !== rawA)?.modelAlias ?? rawA;
  const rawB = queryCmpB && valid.has(queryCmpB) && queryCmpB !== rawA
    ? queryCmpB
    : (legB && valid.has(legB) && legB !== rawA ? legB : fallbackB);
  return [rawA, rawB];
}
