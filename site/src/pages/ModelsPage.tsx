import { useState, type ReactElement } from "react";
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
import type { ModelsHorizonSummary, ModelsPayload } from "../data/types";
import { parseModelsPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeModelsPayload(raw: Readonly<Record<string, unknown>> | undefined): ModelsPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseModelsPayload(raw);
  } catch {
    return null;
  }
}

export function ModelsPage({
  entry, snapshot, timeZone, sections, onLoadCompanion,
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

  const activeView = selectedView ?? primarySlug;
  const activeHorizonMeta = horizons.find((h) => h.slug === activeView) ?? null;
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

  const activeSnap = activeHorizonMeta && activeView !== primarySlug
    ? (sections?.[activeHorizonMeta.sectionId] ?? null)
    : snapshot;
  const data = safeModelsPayload(activeSnap?.payload) ?? (activeView === primarySlug ? primaryData : null);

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

  const modelRows = sortLeaderboard(
    aggregateLeaderboardByModel(filterBySlice(data.leaderboard, filter), data.latestRun),
    sortKey,
    sortDir,
  );
  const filteredTraces = filterBySlice(data.traces, filter);
  const availableModelAliases = new Set(filteredTraces.map((t) => t.modelAlias));
  const activeModelAlias = resolveSelectedModelAlias(modelRows, filteredTraces, selectedModelAlias);
  const modelTraces = findTracesForModel(filteredTraces, activeModelAlias);
  const sortedSeriesIds = [...new Set(modelTraces.map((t) => t.seriesId))].sort((a, b) => a.localeCompare(b));
  const defaultTraceSeries = sortedSeriesIds[0] ?? null;
  const validTraceSeries = selectedTraceSeriesId === null
    ? null
    : (selectedTraceSeriesId !== undefined && sortedSeriesIds.includes(selectedTraceSeriesId)
      ? selectedTraceSeriesId
      : defaultTraceSeries);
  const resolvedViewMode: TraceViewMode =
    traceViewMode ?? (modelTraces.some((t) => t.detailTail.length > 0) ? "detail" : "hourly");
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
