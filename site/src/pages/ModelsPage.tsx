/**
 * Model Performance dashboard page (`#/models`).
 *
 * User docs:
 *   Displays the latest backtest or Monte Carlo run summary (local time),
 *   series/horizon/quantile filters, sortable model leaderboard with saved-
 *   artifact and GCS badges, local-time Forecast vs. Actual trace panel
 *   (`detailTail` 5m / `hourly` envelope toggle + exceedance markers), Monte
 *   Carlo whisker distribution charts with SLA pass-rate badges, and recent
 *   runs history.
 *
 * Maintainer docs:
 *   Depends on `../components/{ModelsViews,MonteCarloChart,StatusBadge,modelsLeaderboard,modelsTraceModel}`,
 *   `../data/{types,validators}`, and `./pageProps`. Degrades cleanly to an
 *   actionable empty state when pending or before the first run completes.
 */
import { useState, type ReactElement } from "react";
import {
  DEFAULT_SORT_DIR,
  filterBySlice,
  filterDistributions,
  findMatchingTrace,
  sortLeaderboard,
  traceKeyOf,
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
    seriesId: null, horizonSeconds: null, targetQuantile: null,
  });
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>("meanPinballKw");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [selectedTraceKey, setSelectedTraceKey] = useState<string | null>(null);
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

  const filteredRows = sortLeaderboard(filterBySlice(data.leaderboard, filter), sortKey, sortDir);
  const filteredTraces = filterBySlice(data.traces, filter);
  const activeTrace = findMatchingTrace(filteredTraces, selectedTraceKey);
  const availableTraceKeys = new Set(filteredTraces.map(traceKeyOf));
  const resolvedViewMode: TraceViewMode =
    traceViewMode ?? (activeTrace && activeTrace.detailTail.length > 0 ? "detail" : "hourly");
  const filteredDistributions = filterDistributions(data.monteCarloDistributions, filter);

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
        entries={filteredRows}
        sortKey={sortKey}
        sortDir={sortDir}
        onSort={handleSort}
        selectedTraceKey={activeTrace ? traceKeyOf(activeTrace) : null}
        availableTraceKeys={availableTraceKeys}
        onSelectTrace={setSelectedTraceKey}
      />
      <ModelsTracePanel
        trace={activeTrace}
        viewMode={resolvedViewMode}
        onViewModeChange={setTraceViewMode}
        timeZone={timeZone}
      />
      <MonteCarloChart distributions={filteredDistributions} />
      <RecentRunsCard runs={data.recentRuns} timeZone={timeZone} />
    </div>
  );
}
