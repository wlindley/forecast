/**
 * Latest-run summary header with filters and recent-runs history table for
 * `ModelsPage` (`#/models`), plus public re-exports for leaderboard & trace views.
 *
 * User docs:
 *   Import `LatestRunSummaryCard`, `ModelsLeaderboardCard`, `ModelsTracePanel`,
 *   and `RecentRunsCard` from this module to compose the Model Performance page.
 *
 * Maintainer docs:
 *   Depends on `./StatusBadge`, `./ModelsLeaderboardTable`, `./ModelsTracePanel`,
 *   `./modelsLeaderboard`, `../data/timeFormat`, and `../data/types`.
 */
import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso, normalizeTimeZone } from "../data/timeFormat";
import type {
  ModelsLatestRun, ModelsRecentRun, ModelsRunMode, SectionStatus,
} from "../data/types";
import { StatusBadge } from "./StatusBadge";
import { formatHorizonLabel, type ModelsFilter } from "./modelsLeaderboard";

export { ModelsLeaderboardCard } from "./ModelsLeaderboardTable";
export { ModelsTracePanel } from "./ModelsTracePanel";

const MODE_META: Readonly<Record<ModelsRunMode, { readonly label: string; readonly cls: string }>> = {
  verify: { label: "verify", cls: "pill pill--accent" },
  train_and_verify: { label: "train_and_verify", cls: "pill pill--ok" },
  monte_carlo: { label: "monte_carlo", cls: "pill pill--warn" },
};

const fmt = (v: number | null, d: number, suffix = ""): string => (v === null ? "n/a" : `${v.toFixed(d)}${suffix}`);

function FilterRow<T extends string | number>({
  label, options, selected, formatOption, onSelect,
}: {
  readonly label: string; readonly options: readonly T[]; readonly selected: T | null;
  readonly formatOption: (v: T) => string; readonly onSelect: (v: T | null) => void;
}): ReactElement | null {
  if (options.length === 0) return null;
  return (
    <div className="segmented" role="group" aria-label={label}>
      <button type="button" className={`seg-btn ${selected === null ? "seg-btn--active" : ""}`} aria-pressed={selected === null} onClick={() => onSelect(null)}>
        All {label}
      </button>
      {options.map((opt) => (
        <button key={String(opt)} type="button" className={`seg-btn ${selected === opt ? "seg-btn--active" : ""}`} aria-pressed={selected === opt} onClick={() => onSelect(opt)}>
          {formatOption(opt)}
        </button>
      ))}
    </div>
  );
}

export function LatestRunSummaryCard({
  title, status, timeZone, run, filter, onFilterChange,
}: {
  readonly title: string; readonly status: SectionStatus; readonly timeZone?: string;
  readonly run: ModelsLatestRun; readonly filter: ModelsFilter;
  readonly onFilterChange: (next: ModelsFilter) => void;
}): ReactElement {
  const mode = MODE_META[run.mode];
  const tz = normalizeTimeZone(timeZone);
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          <p className="meta">
            Completed <span title={formatUtcIso(run.completedUtc)}>{formatLocalDateTime(run.completedUtc, tz)}</span> · Timezone: {tz}
          </p>
        </div>
        <StatusBadge status={status} />
      </div>
      <div className="pill-row">
        <span className={mode.cls} data-run-mode={run.mode}>{mode.label}</span>
        <span className="pill mono">Run: {run.runId}</span>
        <span className="pill">Spec: {run.specName}</span>
        <span className="pill mono">SHA: {run.specSha256.slice(0, 10)}</span>
        <span className="pill">Persistence baseline: {run.includePersistenceBaseline ? "on" : "off"}</span>
      </div>
      <div className="filter-bar">
        <FilterRow label="Series" options={run.seriesIds} selected={filter.seriesId} formatOption={(s) => s} onSelect={(seriesId) => onFilterChange({ ...filter, seriesId })} />
        <FilterRow label="Horizons" options={run.horizonsSeconds} selected={filter.horizonSeconds} formatOption={formatHorizonLabel} onSelect={(horizonSeconds) => onFilterChange({ ...filter, horizonSeconds })} />
        <FilterRow label="Quantiles" options={run.targetQuantiles} selected={filter.targetQuantile} formatOption={(q) => `τ=${q}`} onSelect={(targetQuantile) => onFilterChange({ ...filter, targetQuantile })} />
      </div>
    </section>
  );
}

export function RecentRunsCard({
  runs, timeZone,
}: {
  readonly runs: readonly ModelsRecentRun[];
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Recent Runs History</h2>
        <span className="meta">Latest {runs.length} recorded run{runs.length === 1 ? "" : "s"} (local time)</span>
      </div>
      {runs.length === 0 ? (
        <p className="meta">No historical backtest runs recorded yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Run ID</th><th>Spec</th><th>Mode</th><th>Completed</th><th>Models</th><th>Best Model</th><th>Best Pinball</th><th>Best Coverage</th></tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const mode = MODE_META[r.mode];
                return (
                  <tr key={r.runId}>
                    <td className="mono">{r.runId}</td>
                    <td>{r.specName}</td>
                    <td><span className={mode.cls}>{mode.label}</span></td>
                    <td className="mono" title={formatUtcIso(r.completedUtc)}>{formatLocalDateTime(r.completedUtc, timeZone)}</td>
                    <td className="mono">{r.modelCount}</td>
                    <td className="mono">{r.bestModelAlias ?? "—"}</td>
                    <td className="mono">{fmt(r.bestMeanPinballKw, 3, " kW")}</td>
                    <td className="mono">{fmt(r.bestCoveragePct, 2, "%")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
