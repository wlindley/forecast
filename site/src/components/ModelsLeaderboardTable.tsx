import type { ReactElement } from "react";
import type {
  AggregatedModelRow,
  LeaderboardSortKey,
  SeriesStatusSummary,
  SortDirection,
} from "./modelsLeaderboard";

const SORT_COLS: readonly { readonly key: LeaderboardSortKey; readonly label: string }[] = [
  { key: "normalizedPinballPct", label: "Combined wQL (%)" },
  { key: "pinballSkillScore", label: "Avg Skill" },
  { key: "coveragePct", label: "Coverage" },
  { key: "exceedanceCount", label: "Exceed." },
  { key: "abstentionRatePct", label: "Abstain" },
  { key: "runtimeSeconds", label: "Runtime" },
];

const fmt = (v: number | null, d: number, suffix = ""): string => (v === null ? "n/a" : `${v.toFixed(d)}${suffix}`);

function fmtSkill(v: number | null): string {
  if (v === null) return "n/a";
  return v > 0 ? `+${v.toFixed(3)}` : v.toFixed(3);
}

function coveragePill(cov: number | null): string {
  if (cov === null) return "pill";
  if (cov >= 99.9) return "pill pill--ok";
  if (cov >= 99.0) return "pill pill--warn";
  return "pill pill--err";
}

function seriesTooltip(s: SeriesStatusSummary): string {
  const wql = s.normalizedPinballPct === null ? "n/a" : `${s.normalizedPinballPct.toFixed(3)}%`;
  const cov = s.coveragePct === null ? "n/a" : `${s.coveragePct.toFixed(2)}%`;
  return `${s.seriesId} · wQL ${wql} · Coverage ${cov} · ${s.exceedanceCount} exceedances`;
}

function SeriesStatusPills({ items }: { readonly items: readonly SeriesStatusSummary[] }): ReactElement {
  return (
    <div className="pill-row pill-row--tight">
      {items.map((s) => (
        <span
          key={s.seriesId}
          className={`${coveragePill(s.coveragePct)} mono`}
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
  row, hasTrace, selected, onSelectModel,
}: {
  readonly row: AggregatedModelRow; readonly hasTrace: boolean;
  readonly selected: boolean; readonly onSelectModel: (modelAlias: string) => void;
}): ReactElement {
  return (
    <tr className={selected ? "row--selected" : undefined} data-model-row={row.modelAlias}>
      <td>
        <div>
          {hasTrace ? (
            <button type="button" className="link-btn mono" onClick={() => onSelectModel(row.modelAlias)}>
              {row.modelAlias}
            </button>
          ) : (
            <span className="mono">{row.modelAlias}</span>
          )}{" "}
          <span className="pill">{row.modelKind}</span>
        </div>
        <div className="meta">{row.modelName} v{row.modelVersion}</div>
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
      <td className="mono">{fmt(row.normalizedPinballPct, 3, "%")}</td>
      <td className="mono">{fmtSkill(row.pinballSkillScore)}</td>
      <td><span className={coveragePill(row.coveragePct)}>{fmt(row.coveragePct, 2, "%")}</span></td>
      <td><SeriesStatusPills items={row.seriesBreakdown} /></td>
      <td className="mono">{row.exceedanceCount.toLocaleString("en-US")}</td>
      <td className="mono">{fmt(row.abstentionRatePct, 2, "%")}</td>
      <td className="mono" title={`fit ${row.fitSeconds.toFixed(2)}s · predict ${row.predictSeconds.toFixed(2)}s`}>
        {row.runtimeSeconds.toFixed(2)}s
      </td>
    </tr>
  );
}

export function ModelsLeaderboardCard({
  rows, sortKey, sortDir, onSort, selectedModelAlias, availableModelAliases, onSelectModel,
}: {
  readonly rows: readonly AggregatedModelRow[]; readonly sortKey: LeaderboardSortKey;
  readonly sortDir: SortDirection; readonly onSort: (key: LeaderboardSortKey) => void;
  readonly selectedModelAlias: string | null; readonly availableModelAliases: ReadonlySet<string>;
  readonly onSelectModel: (modelAlias: string) => void;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Model Leaderboard</h2>
        <span className="meta">
          {rows.length} evaluated model{rows.length === 1 ? "" : "s"} · equal-weighted across series · click column headers to sort
        </span>
      </div>
      {rows.length === 0 ? (
        <p className="meta">No leaderboard models match the active filters.</p>
      ) : (
        <div className="table-wrap">
          <table>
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
  readonly col: { readonly key: LeaderboardSortKey; readonly label: string };
  readonly sortKey: LeaderboardSortKey; readonly sortDir: SortDirection;
  readonly onSort: (key: LeaderboardSortKey) => void;
}): ReactElement {
  const active = sortKey === col.key;
  const ariaSort = active ? (sortDir === "asc" ? "ascending" : "descending") : "none";
  return (
    <th aria-sort={ariaSort}>
      <button type="button" className={`sort-btn ${active ? "sort-btn--active" : ""}`} onClick={() => onSort(col.key)}>
        {col.label}{active ? (sortDir === "asc" ? " ▲" : " ▼") : ""}
      </button>
    </th>
  );
}
