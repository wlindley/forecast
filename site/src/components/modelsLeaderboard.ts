/**
 * Pure filtering, sorting, and formatting helpers for the Model Performance
 * leaderboard, trace matcher, and Monte Carlo filter slice.
 *
 * User docs:
 *   Used by `ModelsPage` and `ModelsViews` to filter entries by series,
 *   horizon, and quantile, and sort by any objective, coverage, error, or
 *   runtime metric with nulls always placed last.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Side-effect free so sorting and filtering
 *   can be exhaustively unit-tested without a browser DOM.
 */
import type {
  ModelsLeaderboardEntry,
  ModelsMonteCarloDistribution,
  ModelsTrace,
} from "../data/types";

export type LeaderboardSortKey =
  | "meanPinballKw"
  | "normalizedPinballPct"
  | "pinballSkillScore"
  | "fallbackPinballKw"
  | "coveragePct"
  | "exceedanceCount"
  | "maxShortfallKw"
  | "abstentionRatePct"
  | "maeKw"
  | "rmseKw"
  | "runtimeSeconds";

export type SortDirection = "asc" | "desc";

export interface ModelsFilter {
  readonly seriesId: string | null;
  readonly horizonSeconds: number | null;
  readonly targetQuantile: number | null;
}

export const DEFAULT_SORT_DIR: Readonly<Record<LeaderboardSortKey, SortDirection>> = {
  meanPinballKw: "asc",
  normalizedPinballPct: "asc",
  pinballSkillScore: "desc",
  fallbackPinballKw: "asc",
  coveragePct: "desc",
  exceedanceCount: "asc",
  maxShortfallKw: "asc",
  abstentionRatePct: "asc",
  maeKw: "asc",
  rmseKw: "asc",
  runtimeSeconds: "asc",
};

interface FilterableItem {
  readonly seriesId: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
}

export function matchesModelsFilter(item: FilterableItem, filter: ModelsFilter): boolean {
  if (filter.seriesId !== null && item.seriesId !== filter.seriesId) return false;
  if (filter.horizonSeconds !== null && item.horizonSeconds !== filter.horizonSeconds) return false;
  if (filter.targetQuantile !== null && item.targetQuantile !== filter.targetQuantile) return false;
  return true;
}

export function filterBySlice<T extends FilterableItem>(items: readonly T[], filter: ModelsFilter): readonly T[] {
  return items.filter((item) => matchesModelsFilter(item, filter));
}

export function sortValueOf(entry: ModelsLeaderboardEntry, key: LeaderboardSortKey): number | null {
  if (key === "runtimeSeconds") return entry.fitSeconds + entry.predictSeconds;
  return entry[key];
}

export function sortLeaderboard(
  entries: readonly ModelsLeaderboardEntry[],
  key: LeaderboardSortKey,
  direction: SortDirection,
): readonly ModelsLeaderboardEntry[] {
  const factor = direction === "asc" ? 1 : -1;
  return [...entries].sort((a, b) => {
    const va = sortValueOf(a, key);
    const vb = sortValueOf(b, key);
    if (va === null && vb === null) return a.modelAlias.localeCompare(b.modelAlias);
    if (va === null) return 1;
    if (vb === null) return -1;
    if (va !== vb) return (va - vb) * factor;
    return a.modelAlias.localeCompare(b.modelAlias) || a.seriesId.localeCompare(b.seriesId);
  });
}

export function traceKeyOf(item: {
  readonly seriesId: string;
  readonly modelAlias: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
}): string {
  return `${item.seriesId}|${item.modelAlias}|${item.horizonSeconds}|${item.targetQuantile}`;
}

export function findMatchingTrace(
  traces: readonly ModelsTrace[],
  selectedKey: string | null,
): ModelsTrace | null {
  if (traces.length === 0) return null;
  if (selectedKey !== null) {
    const exact = traces.find((t) => traceKeyOf(t) === selectedKey);
    if (exact) return exact;
  }
  return traces[0];
}

export function formatHorizonLabel(horizonSeconds: number): string {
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
