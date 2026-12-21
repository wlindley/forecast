import type {
  ModelsKind,
  ModelsLatestRun,
  ModelsLeaderboardEntry,
  ModelsMonteCarloDistribution,
  ModelsSavedArtifact,
  ModelsTrace,
} from "../data/types";

export type LeaderboardSortKey =
  | "normalizedPinballPct"
  | "pinballSkillScore"
  | "coveragePct"
  | "exceedanceCount"
  | "abstentionRatePct"
  | "runtimeSeconds";

export type SortDirection = "asc" | "desc";

export interface ModelsFilter {
  readonly horizonSeconds: number | null;
  readonly targetQuantile: number | null;
}

export interface SeriesStatusSummary {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly coveragePct: number | null;
  readonly normalizedPinballPct: number | null;
  readonly exceedanceCount: number;
}

export interface AggregatedModelRow {
  readonly modelAlias: string;
  readonly modelName: string;
  readonly modelVersion: string;
  readonly modelKind: ModelsKind;
  readonly normalizedPinballPct: number | null;
  readonly pinballSkillScore: number | null;
  readonly coveragePct: number | null;
  readonly exceedanceCount: number;
  readonly abstentionRatePct: number | null;
  readonly fitSeconds: number;
  readonly predictSeconds: number;
  readonly runtimeSeconds: number;
  readonly seriesBreakdown: readonly SeriesStatusSummary[];
  readonly savedArtifacts: readonly ModelsSavedArtifact[];
  readonly isStale: boolean;
  readonly staleReason: string | null;
}

export const DEFAULT_SORT_DIR: Readonly<Record<LeaderboardSortKey, SortDirection>> = {
  normalizedPinballPct: "asc",
  pinballSkillScore: "desc",
  coveragePct: "desc",
  exceedanceCount: "asc",
  abstentionRatePct: "asc",
  runtimeSeconds: "asc",
};

const KNOWN_SERIES_LABELS: Readonly<Record<string, string>> = {
  heatpump: "HP",
  nz_emi: "NZ",
  nyiso: "NYISO",
  ercot: "ERCOT",
};

interface FilterableItem {
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
}

export function shortSeriesLabel(seriesId: string): string {
  const parts = seriesId.split(/[:/]/);
  const head = parts[0] ?? seriesId;
  const base = KNOWN_SERIES_LABELS[head.toLowerCase()] ?? (head.split("_")[0] ?? head).slice(0, 4).toUpperCase();
  if (parts.length >= 3) {
    const level = parts[1].toLowerCase();
    const rawKey = parts.slice(2).join("/").trim();
    if (level !== "total" && rawKey) {
      const cleanKey = rawKey.replace(/\s*\([^)]*\)\s*$/, "").trim() || rawKey;
      return `${base}: ${cleanKey}`;
    }
  }
  return base;
}

export function matchesModelsFilter(item: FilterableItem, filter: ModelsFilter): boolean {
  if (filter.horizonSeconds !== null && item.horizonSeconds !== filter.horizonSeconds) return false;
  if (filter.targetQuantile !== null && item.targetQuantile !== filter.targetQuantile) return false;
  return true;
}

export function filterBySlice<T extends FilterableItem>(items: readonly T[], filter: ModelsFilter): readonly T[] {
  return items.filter((item) => matchesModelsFilter(item, filter));
}

function meanOf(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null);
  if (valid.length === 0) return null;
  return valid.reduce((acc, v) => acc + v, 0) / valid.length;
}

function geometricMeanOf(values: readonly (number | null)[]): number | null {
  const valid = values.filter((v): v is number => v !== null && v >= 0);
  if (valid.length === 0) return null;
  if (valid.some((v) => v === 0)) return 0;
  const logSum = valid.reduce((acc, v) => acc + Math.log(v), 0);
  return Math.exp(logSum / valid.length);
}

function groupBySeries(entries: readonly ModelsLeaderboardEntry[]): readonly SeriesStatusSummary[] {
  const bySeries = new Map<string, ModelsLeaderboardEntry[]>();
  for (const e of entries) {
    const list = bySeries.get(e.seriesId) ?? [];
    list.push(e);
    bySeries.set(e.seriesId, list);
  }
  return [...bySeries.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([seriesId, items]) => ({
      seriesId,
      shortLabel: shortSeriesLabel(seriesId),
      coveragePct: meanOf(items.map((i) => i.coveragePct)),
      normalizedPinballPct: meanOf(items.map((i) => i.normalizedPinballPct)),
      exceedanceCount: items.reduce((acc, i) => acc + i.exceedanceCount, 0),
    }));
}

function equalWeightedSeriesAggregate(
  entries: readonly ModelsLeaderboardEntry[],
  pick: (entry: ModelsLeaderboardEntry) => number | null,
  combine: (values: readonly (number | null)[]) => number | null = meanOf,
): number | null {
  const bySeries = new Map<string, (number | null)[]>();
  for (const e of entries) {
    const list = bySeries.get(e.seriesId) ?? [];
    list.push(pick(e));
    bySeries.set(e.seriesId, list);
  }
  const perSeriesMeans = [...bySeries.values()].map(meanOf);
  return combine(perSeriesMeans);
}

function collectUniqueArtifacts(entries: readonly ModelsLeaderboardEntry[]): readonly ModelsSavedArtifact[] {
  const seen = new Set<string>();
  const out: ModelsSavedArtifact[] = [];
  for (const e of entries) {
    if (!e.savedArtifact || seen.has(e.savedArtifact.artifactId)) continue;
    seen.add(e.savedArtifact.artifactId);
    out.push(e.savedArtifact);
  }
  return out;
}

function computeStaleness(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun: ModelsLatestRun | undefined,
): { readonly isStale: boolean; readonly staleReason: string | null } {
  if (!latestRun) return { isStale: false, staleReason: null };
  const alias = entries[0].modelAlias;
  const failed = (latestRun.failedModels ?? []).includes(alias);
  const mismatched = entries.find((e) => {
    const startDiff =
      latestRun.subsetStartUtc != null && e.subsetStartUtc != null && e.subsetStartUtc !== latestRun.subsetStartUtc;
    const endDiff =
      latestRun.subsetEndUtc != null && e.subsetEndUtc != null && e.subsetEndUtc !== latestRun.subsetEndUtc;
    return startDiff || endDiff;
  });
  if (!failed && !mismatched) return { isStale: false, staleReason: null };
  const srcRun = mismatched?.runId ?? entries[0].runId;
  const reason = failed
    ? `Failed in latest run (${latestRun.runId}); showing carried-forward results${srcRun ? ` from ${srcRun}` : ""}.`
    : `Evaluated on an earlier window${srcRun ? ` (${srcRun})` : ""} than latest run ${latestRun.runId}.`;
  return { isStale: true, staleReason: reason };
}

function buildModelRow(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun: ModelsLatestRun | undefined,
): AggregatedModelRow {
  const first = entries[0];
  const fitSeconds = entries.reduce((acc, e) => acc + e.fitSeconds, 0);
  const predictSeconds = entries.reduce((acc, e) => acc + e.predictSeconds, 0);
  const { isStale, staleReason } = computeStaleness(entries, latestRun);
  return {
    modelAlias: first.modelAlias,
    modelName: first.modelName,
    modelVersion: first.modelVersion,
    modelKind: first.modelKind,
    normalizedPinballPct: equalWeightedSeriesAggregate(entries, (e) => e.normalizedPinballPct, geometricMeanOf),
    pinballSkillScore: equalWeightedSeriesAggregate(entries, (e) => e.pinballSkillScore),
    coveragePct: equalWeightedSeriesAggregate(entries, (e) => e.coveragePct),
    exceedanceCount: entries.reduce((acc, e) => acc + e.exceedanceCount, 0),
    abstentionRatePct: equalWeightedSeriesAggregate(entries, (e) => e.abstentionRatePct),
    fitSeconds,
    predictSeconds,
    runtimeSeconds: fitSeconds + predictSeconds,
    seriesBreakdown: groupBySeries(entries),
    savedArtifacts: collectUniqueArtifacts(entries),
    isStale,
    staleReason,
  };
}

export function aggregateLeaderboardByModel(
  entries: readonly ModelsLeaderboardEntry[],
  latestRun?: ModelsLatestRun,
): readonly AggregatedModelRow[] {
  const byModel = new Map<string, ModelsLeaderboardEntry[]>();
  for (const entry of entries) {
    const list = byModel.get(entry.modelAlias) ?? [];
    list.push(entry);
    byModel.set(entry.modelAlias, list);
  }
  return [...byModel.values()].map((items) => buildModelRow(items, latestRun));
}

export function sortLeaderboard(
  rows: readonly AggregatedModelRow[],
  key: LeaderboardSortKey,
  direction: SortDirection,
): readonly AggregatedModelRow[] {
  const factor = direction === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (va === null && vb === null) return a.modelAlias.localeCompare(b.modelAlias);
    if (va === null) return 1;
    if (vb === null) return -1;
    if (va !== vb) return (va - vb) * factor;
    return a.modelAlias.localeCompare(b.modelAlias);
  });
}

export function findTracesForModel(
  traces: readonly ModelsTrace[],
  modelAlias: string | null,
): readonly ModelsTrace[] {
  if (!modelAlias) return [];
  return traces.filter((t) => t.modelAlias === modelAlias);
}

export function resolveSelectedModelAlias(
  rows: readonly AggregatedModelRow[],
  traces: readonly ModelsTrace[],
  selectedAlias: string | null,
): string | null {
  const tracedModels = new Set(traces.map((t) => t.modelAlias));
  if (selectedAlias !== null && tracedModels.has(selectedAlias)) return selectedAlias;
  const firstTracedRow = rows.find((r) => tracedModels.has(r.modelAlias));
  if (firstTracedRow) return firstTracedRow.modelAlias;
  return traces.length > 0 ? traces[0].modelAlias : null;
}

export function formatHorizonLabel(horizonSeconds: number): string {
  if (horizonSeconds === 2_592_000) return "1m";
  if (horizonSeconds === 604_800) return "1w";
  return horizonSeconds % 3600 === 0
    ? `${horizonSeconds / 3600}h`
    : `${Math.round(horizonSeconds / 60)}m`;
}

export function filterDistributions(
  distributions: readonly ModelsMonteCarloDistribution[],
  filter: ModelsFilter,
): readonly ModelsMonteCarloDistribution[] {
  return filterBySlice(distributions, filter);
}
