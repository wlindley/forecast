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
  const single = options.length === 1;
  return (
    <div className="filter-group">
      <span className="filter-label">{label}</span>
      <div className="segmented" role="group" aria-label={label}>
        {!single && (
          <button type="button" className={`seg-btn ${selected === null ? "seg-btn--active" : ""}`} aria-pressed={selected === null} onClick={() => onSelect(null)}>
            All
          </button>
        )}
        {options.map((opt) => {
          const active = single ? true : selected === opt;
          return (
            <button key={String(opt)} type="button" className={`seg-btn ${active ? "seg-btn--active" : ""}`} aria-pressed={active} onClick={() => onSelect(single ? null : opt)}>
              {formatOption(opt)}
            </button>
          );
        })}
      </div>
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
    <section className="card card--compact">
      <div className="run-header-bar">
        <div className="run-header-main">
          <div className="run-title-row">
            <h2>{title}</h2>
            <StatusBadge status={status} />
            <span className={mode.cls} data-run-mode={run.mode}>{mode.label}</span>
            <span className="pill mono" title={`Spec: ${run.specName} · SHA: ${run.specSha256.slice(0, 10)}`}>Run: {run.runId}</span>
            <span className="pill">{run.seriesIds.length} series</span>
            {(run.failedModels?.length ?? 0) > 0 && (
              <span className="pill pill--warn" data-partial-run="1">
                partial ({run.failedModels?.length} failed)
              </span>
            )}
          </div>
          <p className="meta">
            Completed <span title={formatUtcIso(run.completedUtc)}>{formatLocalDateTime(run.completedUtc, tz)}</span> · Timezone: {tz} · Spec: {run.specName} · Persistence baseline: {run.includePersistenceBaseline ? "on" : "off"}
          </p>
        </div>
        <div className="filter-bar">
          <FilterRow label="Horizon" options={run.horizonsSeconds} selected={filter.horizonSeconds} formatOption={formatHorizonLabel} onSelect={(horizonSeconds) => onFilterChange({ ...filter, horizonSeconds })} />
          <FilterRow label="Quantile" options={run.targetQuantiles} selected={filter.targetQuantile} formatOption={(q) => `τ=${q}`} onSelect={(targetQuantile) => onFilterChange({ ...filter, targetQuantile })} />
        </div>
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
