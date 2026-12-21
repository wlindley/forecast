import { useEffect, useState, type ReactElement } from "react";
import {
  DEFAULT_SORT_DIR,
  aggregateLeaderboardByModel,
  filterBySlice,
  filterDistributions,
  findTracesForModel,
  resolveSelectedModelAlias,
  sortLeaderboard,
  type LeaderboardSortKey,
  type ModelsFilter,
  type SortDirection,
} from "../components/modelsLeaderboard";
import {
  COMPARE_HORIZON_VIEW,
  ModelsCompareMatrixCard,
  ModelsHorizonSelector,
  SkippedModelsCard,
} from "../components/ModelsHorizonViews";
import type { TraceViewMode } from "../components/modelsTraceModel";
import {
  LatestRunSummaryCard,
  ModelsLeaderboardCard,
  ModelsTracePanel,
  RecentRunsCard,
} from "../components/ModelsViews";
import { MonteCarloChart } from "../components/MonteCarloChart";
import { StatusBadge } from "../components/StatusBadge";
import type { ModelsHorizonSummary, ModelsPayload, ModelsTrace } from "../data/types";
import { parseModelsPayload, parseModelsTrace } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeModelsPayload(raw: Readonly<Record<string, unknown>> | undefined): ModelsPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseModelsPayload(raw);
  } catch {
    return null;
  }
}

function hydrateModelsTrace(
  trace: ModelsTrace,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>> | undefined,
): ModelsTrace {
  if (!trace.tracePath) return trace;
  const raw = traces?.[trace.tracePath];
  if (!raw) return trace;
  try {
    const parsed = parseModelsTrace(raw);
    return { ...parsed, tracePath: trace.tracePath };
  } catch {
    return trace;
  }
}

export function ModelsPage({
  entry, snapshot, timeZone, sections, onLoadCompanion, traces, onLoadTrace,
}: PageProps): ReactElement {
  const primaryData = safeModelsPayload(snapshot?.payload);
  const horizons = primaryData?.horizons ?? [];
  const primarySlug = primaryData?.horizonSlug ?? horizons[0]?.slug ?? "1h";
  const [selectedView, setSelectedView] = useState<string | null>(null);
  const [filter, setFilter] = useState<ModelsFilter>({ horizonSeconds: null, targetQuantile: null });
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>("normalizedPinballPct");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [selectedModelAlias, setSelectedModelAlias] = useState<string | null>(null);
  const [selectedTraceSeriesId, setSelectedTraceSeriesId] = useState<string | null | undefined>(undefined);
  const [selectedMcSeriesId, setSelectedMcSeriesId] = useState<string | null>(null);
  const [traceViewMode, setTraceViewMode] = useState<TraceViewMode | null>(null);

  const activeView = selectedView ?? primarySlug;
  const activeHorizonMeta = horizons.find((h) => h.slug === activeView) ?? null;
  const activeSnap = activeHorizonMeta && activeView !== primarySlug
    ? (sections?.[activeHorizonMeta.sectionId] ?? null)
    : snapshot;
  const data = safeModelsPayload(activeSnap?.payload) ?? (activeView === primarySlug ? primaryData : null);

  const modelRows = data
    ? sortLeaderboard(aggregateLeaderboardByModel(filterBySlice(data.leaderboard, filter), data.latestRun), sortKey, sortDir)
    : [];
  const filteredTraces = data ? filterBySlice(data.traces, filter) : [];
  const activeModelAlias = data ? resolveSelectedModelAlias(modelRows, filteredTraces, selectedModelAlias) : null;
  const rawModelTraces = findTracesForModel(filteredTraces, activeModelAlias);
  const sortedSeriesIds = [...new Set(rawModelTraces.map((t) => t.seriesId))].sort((a, b) => a.localeCompare(b));
  const defaultTraceSeries = sortedSeriesIds[0] ?? null;
  const validTraceSeries = selectedTraceSeriesId === null
    ? null
    : (selectedTraceSeriesId !== undefined && sortedSeriesIds.includes(selectedTraceSeriesId)
      ? selectedTraceSeriesId
      : defaultTraceSeries);

  const pendingTraceKey = activeView === COMPARE_HORIZON_VIEW
    ? ""
    : rawModelTraces
      .filter((t) => (validTraceSeries === null || t.seriesId === validTraceSeries) && Boolean(t.tracePath) && !traces?.[t.tracePath!])
      .map((t) => t.tracePath!)
      .join("|");

  useEffect(() => {
    if (!onLoadTrace || !pendingTraceKey) return;
    for (const tp of pendingTraceKey.split("|")) onLoadTrace(tp);
  }, [onLoadTrace, pendingTraceKey]);

  if (!snapshot || !primaryData || (primaryData.leaderboard.length === 0 && primaryData.recentRuns.length === 0)) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">
          {entry.summary || "Awaiting first Model Performance backtest snapshot."}
        </p>
        <p className="meta" style={{ marginTop: "0.5rem" }}>
          Trigger a backtest or Monte Carlo experiment on the backtest host and import its snapshot via{" "}
          <span className="mono">python3 -m status_page import-external --section models --file &lt;models.json&gt;</span>.
        </p>
      </section>
    );
  }

  const handleSelectHorizon = (h: ModelsHorizonSummary): void => {
    setSelectedView(h.slug);
    if (h.slug !== primarySlug) onLoadCompanion?.(h.sectionId, h.dataPath);
  };
  const handleSelectCompare = (): void => {
    setSelectedView(COMPARE_HORIZON_VIEW);
    for (const h of horizons) {
      if (h.slug !== primarySlug) onLoadCompanion?.(h.sectionId, h.dataPath);
    }
  };

  if (activeView === COMPARE_HORIZON_VIEW && horizons.length > 0) {
    const payloadsBySlug: Record<string, ModelsPayload | null> = {};
    for (const h of horizons) {
      payloadsBySlug[h.slug] = h.slug === primarySlug
        ? primaryData
        : safeModelsPayload(sections?.[h.sectionId]?.payload);
    }
    return (
      <div className="stack">
        <ModelsHorizonSelector
          horizons={horizons} selectedView={activeView}
          onSelectHorizon={handleSelectHorizon} onSelectCompare={handleSelectCompare}
        />
        <ModelsCompareMatrixCard horizons={horizons} payloadsBySlug={payloadsBySlug} />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="stack">
        <ModelsHorizonSelector
          horizons={horizons} selectedView={activeView}
          onSelectHorizon={handleSelectHorizon} onSelectCompare={handleSelectCompare}
        />
        <section className="card">
          <div className="card-head">
            <h2>{entry.title} ({activeView})</h2>
            <StatusBadge status={activeHorizonMeta?.status ?? entry.status} />
          </div>
          <p className="meta">
            {activeHorizonMeta && !activeSnap
              ? `Loading ${activeHorizonMeta.label} model snapshot…`
              : (activeHorizonMeta?.summary || "Awaiting backtest snapshot for this horizon.")}
          </p>
        </section>
      </div>
    );
  }

  const handleSort = (nextKey: LeaderboardSortKey): void => {
    if (nextKey === sortKey) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(nextKey);
      setSortDir(DEFAULT_SORT_DIR[nextKey]);
    }
  };

  const availableModelAliases = new Set(filteredTraces.map((t) => t.modelAlias));
  const modelTraces = rawModelTraces.map((t) => hydrateModelsTrace(t, traces));
  const hasDetail = modelTraces.some((t) => t.detailTail.length > 0);
  const resolvedViewMode: TraceViewMode =
    traceViewMode === "detail" && !hasDetail
      ? "hourly"
      : (traceViewMode ?? (hasDetail ? "detail" : "hourly"));
  const filteredDistributions = filterDistributions(data.monteCarloDistributions, filter);
  const skippedModels = data.skippedModels ?? data.latestRun.skippedModels ?? [];

  return (
    <div className="stack">
      <ModelsHorizonSelector
        horizons={horizons} selectedView={activeView}
        onSelectHorizon={handleSelectHorizon} onSelectCompare={handleSelectCompare}
      />
      <LatestRunSummaryCard
        title={entry.title}
        status={activeSnap?.status ?? snapshot.status}
        timeZone={timeZone}
        run={data.latestRun}
        filter={filter}
        onFilterChange={setFilter}
      />
      <ModelsLeaderboardCard
        rows={modelRows}
        sortKey={sortKey}
        sortDir={sortDir}
        onSort={handleSort}
        selectedModelAlias={activeModelAlias}
        availableModelAliases={availableModelAliases}
        onSelectModel={setSelectedModelAlias}
        failedModels={data.latestRun.failedModels}
      />
      <SkippedModelsCard skippedModels={skippedModels} />
      <ModelsTracePanel
        traces={modelTraces}
        selectedSeriesId={validTraceSeries}
        onSelectSeries={setSelectedTraceSeriesId}
        viewMode={resolvedViewMode}
        onViewModeChange={setTraceViewMode}
        timeZone={timeZone}
      />
      <MonteCarloChart
        distributions={filteredDistributions}
        selectedSeriesId={selectedMcSeriesId}
        onSelectSeries={setSelectedMcSeriesId}
      />
      <RecentRunsCard runs={data.recentRuns} timeZone={timeZone} />
    </div>
  );
}
