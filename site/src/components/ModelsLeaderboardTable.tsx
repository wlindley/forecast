/**
 * Sortable model leaderboard table for `ModelsPage` (`#/models`).
 *
 * User docs:
 *   Displays evaluated models with sortable objective, coverage, exceedance,
 *   shortfall, abstention, error, and runtime columns, plus saved-artifact IDs,
 *   GCS badges, and trace selection links.
 *
 * Maintainer docs:
 *   Depends on `./modelsLeaderboard` and `../data/types`. Uses `:root` CSS
 *   custom properties exclusively.
 */
import type { ReactElement } from "react";
import type { ModelsLeaderboardEntry } from "../data/types";
import {
  formatHorizonLabel, traceKeyOf,
  type LeaderboardSortKey, type SortDirection,
} from "./modelsLeaderboard";

const SORT_COLS: readonly { readonly key: LeaderboardSortKey; readonly label: string }[] = [
  { key: "meanPinballKw", label: "Pinball (kW)" },
  { key: "normalizedPinballPct", label: "wQL (%)" },
  { key: "pinballSkillScore", label: "Skill" },
  { key: "fallbackPinballKw", label: "Fallback PB" },
  { key: "coveragePct", label: "Coverage" },
  { key: "exceedanceCount", label: "Exceed." },
  { key: "maxShortfallKw", label: "Max Shortfall" },
  { key: "abstentionRatePct", label: "Abstain" },
  { key: "maeKw", label: "MAE" },
  { key: "rmseKw", label: "RMSE" },
  { key: "runtimeSeconds", label: "Runtime" },
];

const fmt = (v: number | null, d: number, suffix = ""): string => (v === null ? "n/a" : `${v.toFixed(d)}${suffix}`);

function coveragePill(cov: number | null): string {
  if (cov === null) return "pill";
  if (cov >= 99.9) return "pill pill--ok";
  if (cov >= 99.0) return "pill pill--warn";
  return "pill pill--err";
}

function LeaderboardRow({
  row, hasTrace, selected, onSelectTrace,
}: {
  readonly row: ModelsLeaderboardEntry; readonly hasTrace: boolean;
  readonly selected: boolean; readonly onSelectTrace: (key: string) => void;
}): ReactElement {
  const key = traceKeyOf(row);
  const runtime = row.fitSeconds + row.predictSeconds;
  return (
    <tr className={selected ? "row--selected" : undefined}>
      <td>
        <div>
          {hasTrace ? (
            <button type="button" className="link-btn mono" onClick={() => onSelectTrace(key)}>{row.modelAlias}</button>
          ) : (
            <span className="mono">{row.modelAlias}</span>
          )}{" "}
          <span className="pill">{row.modelKind}</span>
        </div>
        <div className="meta">{row.modelName} v{row.modelVersion}</div>
        {row.savedArtifact && (
          <div className="pill-row" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            <span className="pill pill--accent mono" data-artifact-badge={row.savedArtifact.artifactId}>{row.savedArtifact.artifactId}</span>
            {row.savedArtifact.gcsUri && <span className="pill pill--ok" data-gcs-badge="1" title={row.savedArtifact.gcsUri}>GCS</span>}
          </div>
        )}
      </td>
      <td className="mono">{row.seriesId}<div className="meta">{formatHorizonLabel(row.horizonSeconds)} · τ={row.targetQuantile}</div></td>
      <td className="mono">{fmt(row.meanPinballKw, 3)}</td>
      <td className="mono">{fmt(row.normalizedPinballPct, 3, "%")}</td>
      <td className="mono">{fmt(row.pinballSkillScore, 3)}</td>
      <td className="mono">{fmt(row.fallbackPinballKw, 3)}</td>
      <td><span className={coveragePill(row.coveragePct)}>{fmt(row.coveragePct, 2, "%")}</span></td>
      <td className="mono">{row.exceedanceCount.toLocaleString("en-US")}</td>
      <td className="mono">{fmt(row.maxShortfallKw, 1, " kW")}</td>
      <td className="mono">{fmt(row.abstentionRatePct, 2, "%")}</td>
      <td className="mono">{fmt(row.maeKw, 1)}</td>
      <td className="mono">{fmt(row.rmseKw, 1)}</td>
      <td className="mono" title={`fit ${row.fitSeconds.toFixed(2)}s · predict ${row.predictSeconds.toFixed(2)}s`}>{runtime.toFixed(2)}s</td>
    </tr>
  );
}

export function ModelsLeaderboardCard({
  entries, sortKey, sortDir, onSort, selectedTraceKey, availableTraceKeys, onSelectTrace,
}: {
  readonly entries: readonly ModelsLeaderboardEntry[]; readonly sortKey: LeaderboardSortKey;
  readonly sortDir: SortDirection; readonly onSort: (key: LeaderboardSortKey) => void;
  readonly selectedTraceKey: string | null; readonly availableTraceKeys: ReadonlySet<string>;
  readonly onSelectTrace: (traceKey: string) => void;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Model Leaderboard</h2>
        <span className="meta">{entries.length} evaluated row{entries.length === 1 ? "" : "s"} · click column headers to sort</span>
      </div>
      {entries.length === 0 ? (
        <p className="meta">No leaderboard rows match the active filters.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th><th>Series / Horizon</th>
                {SORT_COLS.map((c) => {
                  const active = sortKey === c.key;
                  const ariaSort = active ? (sortDir === "asc" ? "ascending" : "descending") : "none";
                  return (
                    <th key={c.key} aria-sort={ariaSort}>
                      <button type="button" className={`sort-btn ${active ? "sort-btn--active" : ""}`} onClick={() => onSort(c.key)}>
                        {c.label}{active ? (sortDir === "asc" ? " ▲" : " ▼") : ""}
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {entries.map((row) => {
                const key = traceKeyOf(row);
                return <LeaderboardRow key={key} row={row} hasTrace={availableTraceKeys.has(key)} selected={key === selectedTraceKey} onSelectTrace={onSelectTrace} />;
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
