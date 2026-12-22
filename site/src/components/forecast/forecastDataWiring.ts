import type {
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ModelsPayload,
  ModelsTrace,
  SectionSnapshot,
} from "../../data/types";
import {
  buildHorizonDeckViews,
  hydrateActiveSeries,
  hydrateModelsTrace,
  parseActiveModelState,
  parseModelsState,
  resolveActiveMode,
  resolveForecastWindow,
  resolveHorizonSlug,
  resolveMultiSeriesSelection,
  resolvePhoneTab,
  resolveSingleSeriesId,
  type ActiveForecastMode,
  type HorizonCardView,
  type HorizonSlug,
  type ParsedSectionState,
  type PhoneForecastTab,
} from "./forecastState";
import { resolveCompareSeriesId, resolveCompareSeriesIds } from "./compareModel";
import { isSeriesScored, type ForecastWindow } from "./headroomModel";
import {
  buildForecastLeaderboard,
  findPersistenceWqlPct,
  resolveComparePair,
  sortForecastLeaderboard,
  type ForecastModelRow,
} from "./leaderboardModel";
import type { LeaderboardSortKey, SortDirection } from "../modelsLeaderboard";

export interface ForecastViewModel {
  readonly horizon: HorizonSlug;
  readonly cards: readonly HorizonCardView[];
  readonly activeCard: HorizonCardView;
  readonly mode: ActiveForecastMode;
  readonly phoneTab: PhoneForecastTab;
  readonly win: ForecastWindow;
  readonly activeState: ParsedSectionState<ActiveModelPayload>;
  readonly modelsState: ParsedSectionState<ModelsPayload>;
  readonly hydratedSeries: readonly ActiveModelSeriesPayload[];
  readonly selectedSeriesIds: readonly string[];
  readonly singleSeriesId: string;
  readonly rows: readonly ForecastModelRow[];
  readonly compareA: string | null;
  readonly compareB: string | null;
  readonly compareSeriesIds: readonly string[];
  readonly compareSeriesId: string | null;
  readonly traceA: ModelsTrace | null;
  readonly traceB: ModelsTrace | null;
  readonly persistenceWqlPct: number | null;
  readonly persistenceByTs: ReadonlyMap<number, number>;
  readonly inspectedModel: ForecastModelRow | null;
  readonly inspectExplicit: boolean;
  readonly pendingActiveTraces: readonly string[];
  readonly pendingSparkTraces: readonly string[];
  readonly pendingCompareTraces: readonly string[];
}

function buildPersistenceMap(
  modelsData: ModelsPayload | null,
  seriesId: string,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): ReadonlyMap<number, number> {
  const out = new Map<number, number>();
  if (!modelsData || !seriesId) return out;
  const raw = modelsData.traces.find(
    (t) => t.seriesId === seriesId && t.modelAlias.toLowerCase().includes("persistence"),
  );
  if (!raw) return out;
  const hydrated = hydrateModelsTrace(raw, traces);
  for (const p of hydrated.detailTail) {
    if (p.forecastKw !== null) out.set(p.tsUtc, p.forecastKw);
  }
  for (const b of hydrated.hourly) {
    if (b.forecastAtMaxActualKw !== null) out.set(b.bucketStartUtc, b.forecastAtMaxActualKw);
  }
  return out;
}

function resolveInspectedModel(
  inspectParam: string | undefined,
  rows: readonly ForecastModelRow[],
): { readonly model: ForecastModelRow | null; readonly explicit: boolean } {
  const rawAlias = inspectParam?.startsWith("model:") ? inspectParam.slice(6) : inspectParam;
  if (rawAlias) {
    const found = rows.find((r) => r.modelAlias === rawAlias);
    if (found) return { model: found, explicit: true };
  }
  return { model: rows.find((r) => r.isActiveChampion) ?? rows[0] ?? null, explicit: false };
}

function collectPendingActiveTraces(
  activeData: ActiveModelPayload | null,
  mode: ActiveForecastMode,
  win: ForecastWindow,
  selectedSeriesIds: readonly string[],
  singleSeriesId: string,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): readonly string[] {
  if (!activeData) return [];
  const targets = mode === "blended"
    ? activeData.series.filter((s) => isSeriesScored(s, win))
    : activeData.series.filter((s) => (mode === "single" ? s.seriesId === singleSeriesId : selectedSeriesIds.includes(s.seriesId)));
  return targets
    .filter((s) => Boolean(s.tracePath) && !traces[s.tracePath!])
    .map((s) => s.tracePath!);
}

function collectPendingSparkTraces(
  cards: readonly HorizonCardView[],
  activeHorizon: HorizonSlug,
  sections: Readonly<Record<string, SectionSnapshot>>,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): readonly string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const card of cards) {
    if (card.slug === activeHorizon || card.headroomSpark.length >= 2) continue;
    const compId = card.activeCompanionId ?? card.preloadActiveId ?? "active_model";
    const comp = sections[compId] ? parseActiveModelState(sections[compId]).data : null;
    if (!comp || (comp.headroom30d?.length ?? 0) >= 2) continue;
    const path = comp.series.find((s) => Boolean(s.tracePath))?.tracePath;
    if (path && !traces[path] && !seen.has(path)) {
      seen.add(path);
      out.push(path);
    }
  }
  return out;
}

function collectPendingCompareTraces(
  rawA: ModelsTrace | null,
  rawB: ModelsTrace | null,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): readonly string[] {
  const pending: string[] = [];
  if (rawA?.tracePath && !traces[rawA.tracePath]) pending.push(rawA.tracePath);
  if (rawB?.tracePath && !traces[rawB.tracePath]) pending.push(rawB.tracePath);
  return pending;
}

function resolveHorizonSections(
  sections: Readonly<Record<string, SectionSnapshot>>,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
  queryHorizon: string | undefined,
) {
  const primaryActive = parseActiveModelState(sections.active_model);
  const primaryModels = parseModelsState(sections.models);
  const primarySlug = resolveHorizonSlug(primaryActive.data?.horizonSlug ?? primaryModels.data?.horizonSlug, "1h");
  const horizon = resolveHorizonSlug(queryHorizon, primarySlug);
  const cards = buildHorizonDeckViews(primaryActive.data, primaryModels.data, sections, traces);
  const activeCard = cards.find((c) => c.slug === horizon) ?? cards[0];
  const activeState = activeCard.activeCompanionId
    ? parseActiveModelState(sections[activeCard.activeCompanionId])
    : primaryActive;
  const modelsState = activeCard.modelsCompanionId
    ? parseModelsState(sections[activeCard.modelsCompanionId])
    : primaryModels;
  return { horizon, cards, activeCard, activeState, modelsState };
}

function buildCompareSlice(
  modelsData: ModelsPayload | null,
  canonicalRows: readonly ForecastModelRow[],
  query: Readonly<Record<string, string>>,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
) {
  const [compareA, compareB] = resolveComparePair(canonicalRows, query.cmpA, query.cmpB, query.cmp);
  const compareSeriesIds = modelsData
    ? resolveCompareSeriesIds(modelsData.traces, modelsData.leaderboard, compareA, compareB)
    : [];
  const compareSeriesId = resolveCompareSeriesId(query.cmpSeries, compareSeriesIds);
  const rawTraceA = modelsData?.traces.find((t) => t.modelAlias === compareA && t.seriesId === compareSeriesId) ?? null;
  const rawTraceB = modelsData?.traces.find((t) => t.modelAlias === compareB && t.seriesId === compareSeriesId) ?? null;
  return {
    compareA, compareB, compareSeriesIds, compareSeriesId,
    traceA: rawTraceA ? hydrateModelsTrace(rawTraceA, traces) : null,
    traceB: rawTraceB ? hydrateModelsTrace(rawTraceB, traces) : null,
    pendingCompareTraces: collectPendingCompareTraces(rawTraceA, rawTraceB, traces),
  };
}

function buildLeaderboardSlices(
  modelsData: ModelsPayload | null,
  activeChampId: string | null,
  sortKey: LeaderboardSortKey,
  sortDir: SortDirection,
) {
  const unsorted = modelsData ? buildForecastLeaderboard(modelsData.leaderboard, modelsData.latestRun, activeChampId) : [];
  return {
    canonicalRows: sortForecastLeaderboard(unsorted, "normalizedPinballPct", "asc"),
    rows: sortForecastLeaderboard(unsorted, sortKey, sortDir),
  };
}

export function buildForecastViewModel(
  sections: Readonly<Record<string, SectionSnapshot>>,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
  query: Readonly<Record<string, string>>,
  sortKey: LeaderboardSortKey,
  sortDir: SortDirection,
): ForecastViewModel {
  const hz = resolveHorizonSections(sections, traces, query.horizon);
  const hydratedSeries = (hz.activeState.data?.series ?? []).map((s) => hydrateActiveSeries(s, traces));
  const allSeriesIds = hydratedSeries.map((s) => s.seriesId);
  const mode = resolveActiveMode(query.mode);
  const win = resolveForecastWindow(query.win, hydratedSeries.some((s) => s.detail24h.length > 0));
  const selectedSeriesIds = resolveMultiSeriesSelection(query.series, hydratedSeries, win);
  const singleSeriesId = resolveSingleSeriesId(query.single, allSeriesIds) ?? "";
  const activeChampId = hz.activeState.data?.activeForecaster?.forecasterId ?? hz.activeCard.activeForecasterId;
  const { canonicalRows, rows } = buildLeaderboardSlices(hz.modelsState.data, activeChampId, sortKey, sortDir);
  const cmp = buildCompareSlice(hz.modelsState.data, canonicalRows, query, traces);
  const { model: inspectedModel, explicit: inspectExplicit } = resolveInspectedModel(query.inspect, canonicalRows);
  return {
    ...hz, ...cmp, mode, phoneTab: resolvePhoneTab(query.ftab),
    win, hydratedSeries, selectedSeriesIds, singleSeriesId, rows,
    persistenceWqlPct: findPersistenceWqlPct(canonicalRows),
    persistenceByTs: buildPersistenceMap(hz.modelsState.data, singleSeriesId, traces),
    inspectedModel, inspectExplicit,
    pendingActiveTraces: collectPendingActiveTraces(hz.activeState.data, mode, win, selectedSeriesIds, singleSeriesId, traces),
    pendingSparkTraces: collectPendingSparkTraces(hz.cards, hz.horizon, sections, traces),
  };
}
