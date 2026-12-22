import type { ReactElement } from "react";
import type { SortDirection } from "../modelsLeaderboard";
import { coverageTone, formatBreachRatio, formatCovPct, formatDurationSec, formatHorizonTitle, formatInt, formatWqlPct } from "./formatters";
import type { HorizonSlug } from "./forecastState";
import type { ForecastModelRow, ForecastSortKey } from "./leaderboardModel";

export interface ForecastLeaderboardProps {
  readonly horizon: HorizonSlug;
  readonly rows: readonly ForecastModelRow[];
  readonly sortKey: ForecastSortKey;
  readonly sortDir: SortDirection;
  readonly selectedModelAlias: string | null;
  readonly compareA: string | null;
  readonly compareB: string | null;
  readonly onSort: (key: ForecastSortKey) => void;
  readonly onSelectModel: (alias: string) => void;
  readonly onSetCompareA: (alias: string) => void;
  readonly onSetCompareB: (alias: string) => void;
  readonly onOpenMobileCompare: () => void;
}

function SortHeader({ label, colKey, sortKey, sortDir, title, onSort }: { readonly label: string; readonly colKey: ForecastSortKey; readonly sortKey: ForecastSortKey; readonly sortDir: SortDirection; readonly title?: string; readonly onSort: (key: ForecastSortKey) => void }): ReactElement {
  const arrow = sortKey === colKey ? (sortDir === "asc" ? "↑" : "↓") : "";
  return (
    <button type="button" className="fc-sort-btn" title={title} onClick={() => onSort(colKey)}>
      <span>{label}</span>{arrow && <span aria-hidden="true">{arrow}</span>}
    </button>
  );
}

function RowBadge({ row }: { readonly row: ForecastModelRow }): ReactElement | null {
  if (row.isActiveChampion) return <span className="pill pill--accent">Active</span>;
  if (row.isWarmup) return <span className="pill pill--warn">Warmup</span>;
  if (row.isStale) return <span className="pill pill--muted" title={row.staleReason ?? undefined}>Carried</span>;
  return null;
}

function CompareSlotCell({ alias, isA, isB, onSetA, onSetB }: { readonly alias: string; readonly isA: boolean; readonly isB: boolean; readonly onSetA: () => void; readonly onSetB: () => void }): ReactElement {
  return (
    <div className="cmp-btn-pair" onClick={(e) => e.stopPropagation()}>
      <button type="button" className={`cmp-slot-btn${isA ? " is-a" : ""}`} aria-pressed={isA} aria-label={`Set ${alias} as Compare Model A`} onClick={onSetA}>A</button>
      <button type="button" className={`cmp-slot-btn${isB ? " is-b" : ""}`} aria-pressed={isB} aria-label={`Set ${alias} as Compare Model B`} onClick={onSetB}>B</button>
    </div>
  );
}

function formatOverPct(value: number | null): string {
  return value === null ? "—" : `+${value.toFixed(1)}%`;
}

function formatMaxExcPct(value: number | null): string {
  return value === null ? "—" : `${value.toFixed(1)}%`;
}

function maxExcTone(value: number | null): "ok" | "warn" | "err" | "muted" {
  if (value === null) return "muted";
  if (value === 0) return "ok";
  if (value >= 25) return "err";
  return "warn";
}

function LeaderboardRow({ row, baselineWql, selected, isA, isB, onSelect, onSetA, onSetB }: { readonly row: ForecastModelRow; readonly baselineWql: number; readonly selected: boolean; readonly isA: boolean; readonly isB: boolean; readonly onSelect: () => void; readonly onSetA: () => void; readonly onSetB: () => void }): ReactElement {
  const tone = coverageTone(row.coveragePct);
  const excTone = maxExcTone(row.maxExceedancePct);
  const barPct = row.normalizedPinballPct !== null && baselineWql > 0 ? Math.min(100, Math.round((row.normalizedPinballPct / baselineWql) * 100)) : 0;
  const isPers = row.modelAlias.toLowerCase().includes("persistence");
  const shareLabel = row.exceedanceLossSharePct !== null ? `${Math.round(row.exceedanceLossSharePct)}% exc` : null;
  return (
    <tr className={selected ? "is-clickable selected" : "is-clickable"} onClick={onSelect} data-leaderboard-row={row.modelAlias}>
      <td className="col-pin">
        <div className="fc-model-cell">
          <span className="fc-model-name" title={`${row.modelName}@${row.modelVersion}`}>{row.modelAlias}</span>
          <div className="fc-model-sub"><RowBadge row={row} /><span className="mono">{row.modelKind}</span></div>
        </div>
      </td>
      <td className="r"><div className="fc-wql-cell"><strong className="mono">{formatWqlPct(row.normalizedPinballPct)}</strong><div className="fc-delta-track"><div className={`fc-delta-fill${isPers ? " fc-delta-fill--muted" : ""}`} style={{ width: `${barPct}%` }} /></div></div></td>
      <td className="r"><div className="fc-cov-stack mono"><span className={`fc-cov-pct${tone !== "muted" ? ` fc-cov-pct--${tone}` : ""}`}>{formatCovPct(row.coveragePct)}</span><span className="fc-cov-denom">({formatBreachRatio(row.exceedanceCount, row.evaluatedSlots, undefined, true)})</span></div></td>
      <td className="r" title="Mean over-forecast padding (% of mean |actual|) and % of wQL from exceedances"><div className="fc-cov-stack mono"><span>{formatOverPct(row.overForecastPct)}</span>{shareLabel && <span className="fc-cov-denom">{shareLabel}</span>}</div></td>
      <td className="r mono" title="Worst single-slot exceedance shortfall across series (% of mean |actual|)"><span className={excTone !== "muted" ? `fc-cov-pct--${excTone}` : ""}>{formatMaxExcPct(row.maxExceedancePct)}</span></td>
      <td><CompareSlotCell alias={row.modelAlias} isA={isA} isB={isB} onSetA={onSetA} onSetB={onSetB} /></td>
      <td className="r mono">{row.pinballSkillScore !== null ? `${row.pinballSkillScore > 0 ? "+" : ""}${(row.pinballSkillScore * 100).toFixed(1)}%` : "—"}</td>
      <td className="r mono">{row.abstentionRatePct !== null ? `${row.abstentionRatePct.toFixed(2)}% (${formatInt(row.abstainedSlots)})` : "—"}</td>
      <td className="r mono">{formatDurationSec(row.runtimeSeconds)}</td>
    </tr>
  );
}

function LeaderboardHead({ sortKey, sortDir, onSort }: { readonly sortKey: ForecastSortKey; readonly sortDir: SortDirection; readonly onSort: (k: ForecastSortKey) => void }): ReactElement {
  return (
    <thead>
      <tr>
        <th className="col-pin">Model</th>
        <th className="r"><SortHeader label="wQL %" colKey="normalizedPinballPct" sortKey={sortKey} sortDir={sortDir} onSort={onSort} /></th>
        <th className="r"><SortHeader label="Coverage (b/N)" colKey="coveragePct" sortKey={sortKey} sortDir={sortDir} onSort={onSort} /></th>
        <th className="r"><SortHeader label="Over-Fcst %" colKey="overForecastPct" sortKey={sortKey} sortDir={sortDir} title="Mean over-forecast excess (% of mean |actual|) & exceedance share of wQL" onSort={onSort} /></th>
        <th className="r"><SortHeader label="Max Exc %" colKey="maxExceedancePct" sortKey={sortKey} sortDir={sortDir} title="Worst single-slot exceedance shortfall (% of mean |actual|)" onSort={onSort} /></th>
        <th>Cmp</th>
        <th className="r"><SortHeader label="Skill" colKey="pinballSkillScore" sortKey={sortKey} sortDir={sortDir} onSort={onSort} /></th>
        <th className="r"><SortHeader label="Abstain %" colKey="abstentionRatePct" sortKey={sortKey} sortDir={sortDir} onSort={onSort} /></th>
        <th className="r"><SortHeader label="Time" colKey="runtimeSeconds" sortKey={sortKey} sortDir={sortDir} onSort={onSort} /></th>
      </tr>
    </thead>
  );
}

function PhoneCompareBanner({ compareA, compareB, onOpen }: { readonly compareA: string; readonly compareB: string; readonly onOpen: () => void }): ReactElement {
  return (
    <div className="fc-phone-compare-banner" data-phone-compare-banner="1">
      <div className="fc-phone-compare-names">
        <span className="compare-slot-badge slot-a">A</span><span className="fc-trunc">{compareA}</span>
        <span className="fc-vs-label">vs</span>
        <span className="compare-slot-badge slot-b">B</span><span className="fc-trunc">{compareB}</span>
      </div>
      <button type="button" className="contrib-jump" onClick={onOpen}>Open Graph →</button>
    </div>
  );
}

export function ForecastLeaderboard(props: ForecastLeaderboardProps): ReactElement {
  const persRow = props.rows.find((r) => r.modelAlias.toLowerCase().includes("persistence"));
  const baselineWql = persRow?.normalizedPinballPct ?? Math.max(0.001, ...props.rows.map((r) => r.normalizedPinballPct ?? 0));
  return (
    <div className="stack" data-forecast-leaderboard="1">
      {props.compareA && props.compareB && <PhoneCompareBanner compareA={props.compareA} compareB={props.compareB} onOpen={props.onOpenMobileCompare} />}
      <section className="card" aria-label="Model Leaderboard">
        <div className="card-header">
          <span className="card-title">Model Leaderboard · {formatHorizonTitle(props.horizon)}</span>
          <span className="card-meta">{props.rows.length} models · Select row for dossier · A/B to compare</span>
        </div>
        {props.rows.length === 0 ? (
          <div className="fc-status-note">No backtest models available for {formatHorizonTitle(props.horizon)}.</div>
        ) : (
          <div className="qtable-wrap">
            <table className="qtable">
              <LeaderboardHead sortKey={props.sortKey} sortDir={props.sortDir} onSort={props.onSort} />
              <tbody>
                {props.rows.map((row) => (
                  <LeaderboardRow key={row.modelAlias} row={row} baselineWql={baselineWql} selected={row.modelAlias === props.selectedModelAlias} isA={row.modelAlias === props.compareA} isB={row.modelAlias === props.compareB} onSelect={() => props.onSelectModel(row.modelAlias)} onSetA={() => props.onSetCompareA(row.modelAlias)} onSetB={() => props.onSetCompareB(row.modelAlias)} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
