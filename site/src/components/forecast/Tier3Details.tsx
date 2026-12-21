import type { ReactElement } from "react";
import { formatLocalDateTime } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry, ModelsMetricQuantiles, ModelsMonteCarloDistribution, ModelsRecentRun, ModelsSkippedModel } from "../../data/types";
import { aggregateMonteCarloByModel, slaBadgeClass } from "../MonteCarloChart";
import { formatCovPct, formatPowerKw } from "./formatters";

const MC_SVG_W = 540;
const MC_PAD_L = 176;
const MC_PAD_R = 18;
const MC_PAD_T = 20;
const MC_PAD_B = 26;
const MC_ROW_H = 30;

export interface Tier3DetailsProps {
  readonly distributions: readonly ModelsMonteCarloDistribution[];
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly skippedModels: readonly ModelsSkippedModel[];
  readonly recentRuns: readonly ModelsRecentRun[];
  readonly timeZone?: string;
}

interface WhiskerItem { readonly key: string; readonly label: string; readonly q: ModelsMetricQuantiles; }

function truncateAlias(alias: string, maxChars = 24): string {
  return alias.length <= maxChars ? alias : `${alias.slice(0, maxChars - 1)}…`;
}

function boundsForWhiskers(items: readonly WhiskerItem[], refLine?: number): readonly [number, number] {
  const vals: number[] = [];
  for (const it of items) for (const v of [it.q.min, it.q.p05, it.q.p50, it.q.p95, it.q.max]) if (v !== null && Number.isFinite(v)) vals.push(v);
  if (refLine !== undefined) vals.push(refLine);
  if (vals.length === 0) return [0, 1];
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const pad = rawMax > rawMin ? (rawMax - rawMin) * 0.08 : 0.1;
  return [rawMin >= 0 ? Math.max(0, rawMin - pad) : rawMin - pad, rawMax + pad];
}

function WhiskerRow({ item, cy, xOf }: { readonly item: WhiskerItem; readonly cy: number; readonly xOf: (v: number) => number }): ReactElement {
  const q = item.q;
  const ok = q.min !== null && q.max !== null && q.p05 !== null && q.p95 !== null && q.p50 !== null;
  return (
    <g>
      <text x={MC_PAD_L - 8} y={cy + 3.5} textAnchor="end" fontFamily="var(--font-mono)" fontSize="10" fill="var(--text)">{truncateAlias(item.label)}</text>
      {ok && (
        <>
          <line x1={xOf(q.min!)} y1={cy} x2={xOf(q.max!)} y2={cy} stroke="var(--muted)" strokeWidth="1.4" />
          <rect x={xOf(q.p05!)} y={cy - 5} width={Math.max(2, xOf(q.p95!) - xOf(q.p05!))} height={10} rx={2} fill="var(--accent-bg)" stroke="var(--accent)" strokeWidth="1.3" />
          <circle cx={xOf(q.p50!)} cy={cy} r={3.2} fill="var(--accent)" />
        </>
      )}
      <title>{item.label}</title>
    </g>
  );
}

function SafeWhiskerChart({ title, items, digits, suffix, refLine }: { readonly title: string; readonly items: readonly WhiskerItem[]; readonly digits: number; readonly suffix: string; readonly refLine?: number }): ReactElement {
  const [minX, maxX] = boundsForWhiskers(items, refLine);
  const xOf = (v: number): number => MC_PAD_L + Math.max(0, Math.min(1, (v - minX) / Math.max(1e-6, maxX - minX))) * (MC_SVG_W - MC_PAD_L - MC_PAD_R);
  const svgH = MC_PAD_T + Math.max(1, items.length) * MC_ROW_H + MC_PAD_B;
  return (
    <div className="fc-mc-card">
      <div className="fc-mc-head"><strong>{title}</strong><span className="meta">min · p05–p95 · p50 · max</span></div>
      <svg className="forecast-svg" viewBox={`0 0 ${MC_SVG_W} ${svgH}`} role="img" aria-label={title}>
        {[0, 0.5, 1].map((frac, idx) => {
          const val = minX + (maxX - minX) * frac;
          return <g key={idx}><line x1={xOf(val)} y1={MC_PAD_T} x2={xOf(val)} y2={svgH - MC_PAD_B} stroke="var(--grid-line)" /><text x={xOf(val)} y={svgH - 8} textAnchor={idx === 0 ? "start" : idx === 2 ? "end" : "middle"} fontFamily="var(--font-mono)" fontSize="9.5" fill="var(--muted)">{`${val.toFixed(digits)}${suffix}`}</text></g>;
        })}
        {refLine !== undefined && <line x1={xOf(refLine)} y1={MC_PAD_T - 4} x2={xOf(refLine)} y2={svgH - MC_PAD_B} stroke="var(--ok)" strokeWidth="1.2" strokeDasharray="4 3" />}
        {items.map((item, idx) => <WhiskerRow key={item.key} item={item} cy={MC_PAD_T + idx * MC_ROW_H + MC_ROW_H / 2} xOf={xOf} />)}
      </svg>
    </div>
  );
}

function MonteCarloSection({ distributions }: { readonly distributions: readonly ModelsMonteCarloDistribution[] }): ReactElement | null {
  const combined = aggregateMonteCarloByModel(distributions);
  if (combined.length === 0) return null;
  const targetCov = distributions[0].slaTargetCoveragePct;
  return (
    <details className="tier3">
      <summary><span>Monte Carlo Stress-Test Summary ({combined.length} models)</span><span className="card-meta">SLA ≥ {targetCov.toFixed(1)}%</span></summary>
      <div className="fc-tier3-body">
        <div className="pill-row pill-row--tight">
          {combined.map((r) => <span key={r.modelAlias} className={slaBadgeClass(r.slaPassRatePct)}><span className="mono">{r.modelAlias}</span>: {r.slaPassCount}/{r.trialCount} ({r.slaPassRatePct.toFixed(1)}%)</span>)}
        </div>
        <div className="fc-mc-grid">
          <SafeWhiskerChart title="Combined wQL (%)" items={combined.map((r) => ({ key: r.modelAlias, label: r.modelAlias, q: r.wql }))} digits={3} suffix="%" />
          <SafeWhiskerChart title="Coverage (%)" items={combined.map((r) => ({ key: r.modelAlias, label: r.modelAlias, q: r.coverage }))} digits={2} suffix="%" refLine={targetCov} />
        </div>
      </div>
    </details>
  );
}

function TimelineSection({ timeline, timeZone }: { readonly timeline: readonly ActiveForecasterTimelineEntry[]; readonly timeZone?: string }): ReactElement | null {
  if (timeline.length === 0) return null;
  return (
    <details className="tier3">
      <summary><span>Active Forecaster Schedule Timeline ({timeline.length})</span><span className="card-meta">Promotion history</span></summary>
      <div className="fc-tier3-body"><div className="qtable-wrap"><table className="qtable">
        <thead><tr><th>Forecaster</th><th>Effective</th><th>Artifact</th><th>Reason</th></tr></thead>
        <tbody>{timeline.map((t) => <tr key={`${t.effectiveFromUtc}-${t.forecasterId}`}><td className="mono">{t.forecasterId}</td><td className="mono">{formatLocalDateTime(t.effectiveFromUtc, timeZone)}</td><td className="mono">{t.artifactId ?? "—"}</td><td className="summary-cell">{t.reason || "—"}</td></tr>)}</tbody>
      </table></div></div>
    </details>
  );
}

function SkippedSection({ skippedModels }: { readonly skippedModels: readonly ModelsSkippedModel[] }): ReactElement | null {
  if (skippedModels.length === 0) return null;
  return (
    <details className="tier3">
      <summary><span>Skipped / Incompatible Models ({skippedModels.length})</span><span className="card-meta">Horizon constraints</span></summary>
      <div className="fc-tier3-body"><div className="qtable-wrap"><table className="qtable">
        <thead><tr><th>Model</th><th>Kind</th><th>Reason</th></tr></thead>
        <tbody>{skippedModels.map((m) => <tr key={`${m.modelAlias}-${m.horizonSeconds}`}><td className="mono">{m.modelAlias}</td><td className="mono">{m.modelKind}</td><td className="summary-cell">{m.reason}</td></tr>)}</tbody>
      </table></div></div>
    </details>
  );
}

function RecentRunsSection({ recentRuns, timeZone }: { readonly recentRuns: readonly ModelsRecentRun[]; readonly timeZone?: string }): ReactElement | null {
  if (recentRuns.length === 0) return null;
  return (
    <details className="tier3">
      <summary><span>Recent Backtest Runs ({recentRuns.length})</span><span className="card-meta">Latest: {recentRuns[0].runId}</span></summary>
      <div className="fc-tier3-body"><div className="qtable-wrap"><table className="qtable">
        <thead><tr><th>Run ID</th><th>Mode</th><th>Completed</th><th>Best Model</th><th className="r">Pinball</th><th className="r">Coverage</th></tr></thead>
        <tbody>{recentRuns.map((run) => <tr key={run.runId}><td className="mono">{run.runId}</td><td className="mono">{run.mode}</td><td className="mono">{formatLocalDateTime(run.completedUtc, timeZone)}</td><td className="mono">{run.bestModelAlias ?? "—"}</td><td className="r mono">{formatPowerKw(run.bestMeanPinballKw)}</td><td className="r mono">{formatCovPct(run.bestCoveragePct)}</td></tr>)}</tbody>
      </table></div></div>
    </details>
  );
}

export function Tier3Details({ distributions, timeline, skippedModels, recentRuns, timeZone }: Tier3DetailsProps): ReactElement {
  return (
    <div className="stack" data-tier3-details="1">
      <MonteCarloSection distributions={distributions} />
      <TimelineSection timeline={timeline} timeZone={timeZone} />
      <SkippedSection skippedModels={skippedModels} />
      <RecentRunsSection recentRuns={recentRuns} timeZone={timeZone} />
    </div>
  );
}
