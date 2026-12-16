import type { ReactElement } from "react";
import { coverageTintClass } from "./coverageTone";
import type {
  AggregatedModelRow,
  LeaderboardSortKey,
  SeriesStatusSummary,
  SortDirection,
} from "./modelsLeaderboard";

interface SortColumnDef {
  readonly key: LeaderboardSortKey;
  readonly label: string;
  readonly align: "left" | "right";
}

const SORT_COLS: readonly SortColumnDef[] = [
  { key: "normalizedPinballPct", label: "Combined wQL (%)", align: "right" },
  { key: "pinballSkillScore", label: "Avg Skill", align: "right" },
  { key: "coveragePct", label: "Coverage", align: "left" },
  { key: "exceedanceCount", label: "Exceed.", align: "right" },
  { key: "abstentionRatePct", label: "Abstain", align: "right" },
  { key: "runtimeSeconds", label: "Runtime", align: "right" },
];

const fmt = (v: number | null, d: number, suffix = ""): string => (v === null ? "n/a" : `${v.toFixed(d)}${suffix}`);

function fmtSkill(v: number | null): string {
  if (v === null) return "n/a";
  return v > 0 ? `+${v.toFixed(3)}` : v.toFixed(3);
}

function seriesTooltip(s: SeriesStatusSummary): string {
  const wql = s.normalizedPinballPct === null ? "n/a" : `${s.normalizedPinballPct.toFixed(3)}%`;
  const cov = s.coveragePct === null ? "n/a" : `${s.coveragePct.toFixed(2)}%`;
  return `${s.seriesId} · wQL ${wql} · Coverage ${cov} · ${s.exceedanceCount} exceedances`;
}

function SeriesStatusPills({
  items, targetQuantile,
}: {
  readonly items: readonly SeriesStatusSummary[];
  readonly targetQuantile: number;
}): ReactElement {
  return (
    <div className="pill-row pill-row--tight pill-row--nowrap">
      {items.map((s) => (
        <span
          key={s.seriesId}
          className={`${coverageTintClass(s.coveragePct, targetQuantile)} mono`}
          data-series-pill={s.seriesId}
          title={seriesTooltip(s)}
        >
          {s.shortLabel} {fmt(s.coveragePct, 2, "%")}
        </span>
      ))}
    </div>
  );
}

function LeaderboardRow({
  row, hasTrace, selected, targetQuantile, onSelectModel,
}: {
  readonly row: AggregatedModelRow; readonly hasTrace: boolean;
  readonly selected: boolean; readonly targetQuantile: number;
  readonly onSelectModel: (modelAlias: string) => void;
}): ReactElement {
  const showSubtitle = row.modelName !== row.modelAlias;
  const rowClass = [selected ? "row--selected" : "", hasTrace ? "row--clickable" : ""].filter(Boolean).join(" ") || undefined;
  return (
    <tr
      className={rowClass}
      data-model-row={row.modelAlias}
      onClick={hasTrace ? () => onSelectModel(row.modelAlias) : undefined}
    >
      <td title={`${row.modelName} v${row.modelVersion}`}>
        <div className="model-cell-main">
          {hasTrace ? (
            <button
              type="button"
              className="link-btn mono"
              onClick={(e) => { e.stopPropagation(); onSelectModel(row.modelAlias); }}
            >
              {row.modelAlias}
            </button>
          ) : (
            <span className="mono">{row.modelAlias}</span>
          )}
          <span className={`pill ${row.modelKind === "trainable" ? "pill--accent" : ""}`}>{row.modelKind}</span>
          {row.isStale && (
            <span className="pill pill--warn" data-stale-badge={row.modelAlias} title={row.staleReason ?? "Stale backtest result"}>
              stale
            </span>
          )}
        </div>
        {showSubtitle && <div className="meta">{row.modelName} v{row.modelVersion}</div>}
        {row.savedArtifacts.length > 0 && (
          <div className="pill-row pill-row--tight" style={{ marginTop: "0.25rem" }}>
            {row.savedArtifacts.map((art) => (
              <span key={art.artifactId} className="pill pill--accent mono" data-artifact-badge={art.artifactId}>
                {art.artifactId}
              </span>
            ))}
            {row.savedArtifacts.some((a) => a.gcsUri !== null) && (
              <span className="pill pill--ok" data-gcs-badge="1">GCS</span>
            )}
          </div>
        )}
      </td>
      <td className="mono num num--strong">{fmt(row.normalizedPinballPct, 3, "%")}</td>
      <td className="mono num">{fmtSkill(row.pinballSkillScore)}</td>
      <td><span className={`${coverageTintClass(row.coveragePct, targetQuantile)} mono`}>{fmt(row.coveragePct, 2, "%")}</span></td>
      <td><SeriesStatusPills items={row.seriesBreakdown} targetQuantile={targetQuantile} /></td>
      <td className="mono num">{row.exceedanceCount.toLocaleString("en-US")}</td>
      <td className="mono num">{fmt(row.abstentionRatePct, 2, "%")}</td>
      <td className="mono num" title={`fit ${row.fitSeconds.toFixed(2)}s · predict ${row.predictSeconds.toFixed(2)}s`}>
        {row.runtimeSeconds.toFixed(2)}s
      </td>
    </tr>
  );
}

export function ModelsLeaderboardCard({
  rows, sortKey, sortDir, onSort, selectedModelAlias, availableModelAliases, onSelectModel,
  failedModels = [], targetQuantile = 0.99,
}: {
  readonly rows: readonly AggregatedModelRow[]; readonly sortKey: LeaderboardSortKey;
  readonly sortDir: SortDirection; readonly onSort: (key: LeaderboardSortKey) => void;
  readonly selectedModelAlias: string | null; readonly availableModelAliases: ReadonlySet<string>;
  readonly onSelectModel: (modelAlias: string) => void;
  readonly failedModels?: readonly string[];
  readonly targetQuantile?: number;
}): ReactElement {
  const staleRows = rows.filter((r) => r.isStale);
  return (
    <section className="card">
      <div className="card-head">
        <h2>Model Leaderboard</h2>
        <span className="meta">
          {rows.length} evaluated model{rows.length === 1 ? "" : "s"} · equal-weighted across series · click column headers to sort
        </span>
      </div>
      {(failedModels.length > 0 || staleRows.length > 0) && (
        <p className="meta" data-stale-warning="1" style={{ marginBottom: "0.75rem" }}>
          <span className="pill pill--warn" style={{ marginRight: "0.5rem" }}>partial run</span>
          {failedModels.length > 0
            ? `Failed in latest run: ${failedModels.join(", ")}. `
            : ""}
          {staleRows.length > 0
            ? `Stale carried-forward results shown for: ${staleRows.map((r) => r.modelAlias).join(", ")}.`
            : "Some models are missing from the latest run."}
        </p>
      )}
      {rows.length === 0 ? (
        <p className="meta">No leaderboard models match the active filters.</p>
      ) : (
        <div className="table-wrap">
          <table className="leaderboard-table">
            <thead>
              <tr>
                <th>Model</th>
                {SORT_COLS.slice(0, 3).map((c) => (
                  <SortHeaderCell key={c.key} col={c} sortKey={sortKey} sortDir={sortDir} onSort={onSort} />
                ))}
                <th>Per-Series Coverage</th>
                {SORT_COLS.slice(3).map((c) => (
                  <SortHeaderCell key={c.key} col={c} sortKey={sortKey} sortDir={sortDir} onSort={onSort} />
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <LeaderboardRow
                  key={row.modelAlias}
                  row={row}
                  hasTrace={availableModelAliases.has(row.modelAlias)}
                  selected={row.modelAlias === selectedModelAlias}
                  targetQuantile={targetQuantile}
                  onSelectModel={onSelectModel}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function SortHeaderCell({
  col, sortKey, sortDir, onSort,
}: {
  readonly col: SortColumnDef;
  readonly sortKey: LeaderboardSortKey; readonly sortDir: SortDirection;
  readonly onSort: (key: LeaderboardSortKey) => void;
}): ReactElement {
  const active = sortKey === col.key;
  const ariaSort = active ? (sortDir === "asc" ? "ascending" : "descending") : "none";
  return (
    <th aria-sort={ariaSort} className={col.align === "right" ? "num" : undefined}>
      <button type="button" className={`sort-btn ${active ? "sort-btn--active" : ""}`} onClick={() => onSort(col.key)}>
        {col.label}{active ? (sortDir === "asc" ? " ▲" : " ▼") : ""}
      </button>
    </th>
  );
}
