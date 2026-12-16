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
import type { TraceViewMode } from "../components/modelsTraceModel";
import {
  LatestRunSummaryCard,
  ModelsLeaderboardCard,
  ModelsTracePanel,
  RecentRunsCard,
} from "../components/ModelsViews";
import { MonteCarloChart } from "../components/MonteCarloChart";
import { StatusBadge } from "../components/StatusBadge";
import type { ModelsPayload } from "../data/types";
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

export function ModelsPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safeModelsPayload(snapshot?.payload);
  const [filter, setFilter] = useState<ModelsFilter>({
    horizonSeconds: null, targetQuantile: null,
  });
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>("normalizedPinballPct");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [selectedModelAlias, setSelectedModelAlias] = useState<string | null>(null);
  const [selectedTraceSeriesId, setSelectedTraceSeriesId] = useState<string | null>(null);
  const [selectedMcSeriesId, setSelectedMcSeriesId] = useState<string | null>(null);
  const [traceViewMode, setTraceViewMode] = useState<TraceViewMode | null>(null);

  if (!snapshot || !data || (data.leaderboard.length === 0 && data.recentRuns.length === 0)) {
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
  const validTraceSeries = selectedTraceSeriesId !== null && modelTraces.some((t) => t.seriesId === selectedTraceSeriesId)
    ? selectedTraceSeriesId
    : null;
  const resolvedViewMode: TraceViewMode =
    traceViewMode ?? (modelTraces.some((t) => t.detailTail.length > 0) ? "detail" : "hourly");
  const filteredDistributions = filterDistributions(data.monteCarloDistributions, filter);
  const activeTargetQuantile = filter.targetQuantile ?? data.latestRun.targetQuantiles[0] ?? 0.99;

  return (
    <div className="stack">
      <LatestRunSummaryCard
        title={entry.title}
        status={snapshot.status}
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
        targetQuantile={activeTargetQuantile}
      />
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
