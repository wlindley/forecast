/**
 * Zero-dependency 30-day SVG trend charts for agent throughput and estimated USD spend.
 *
 * User docs:
 *   Renders stacked daily run counts (ok vs. error) and daily Estimated
 *   API-Equivalent USD bar charts across the trailing 30 UTC days.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Uses `:root` CSS custom properties
 *   exclusively (zero raw color literals).
 */
import type { ReactElement } from "react";
import type { OpsDailyTrendPoint } from "../data/types";

const W = 320;
const H = 112;
const PAD_L = 34;
const PAD_R = 10;
const PAD_T = 14;
const PAD_B = 22;

function RunsTrendCard({ days }: { readonly days: readonly OpsDailyTrendPoint[] }): ReactElement {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxRuns = Math.max(1, ...days.map((d) => d.totalRuns));
  const total30d = days.reduce((acc, d) => acc + d.totalRuns, 0);
  const slotW = days.length > 0 ? plotW / days.length : plotW;
  const barW = Math.max(2, slotW - 1.5);
  return (
    <div className="trend-card">
      <div className="trend-head">
        <span className="kpi-label">Daily Agent &amp; Shepherd Runs (30d)</span>
        <span className="mono">{total30d} total</span>
      </div>
      {days.length === 0 ? (
        <p className="meta">No run history recorded yet.</p>
      ) : (
        <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="30-day agent runs trend">
          <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <text x={PAD_L - 4} y={PAD_T + 4} textAnchor="end" fontSize="9" fill="var(--muted)">{maxRuns}</text>
          <text x={PAD_L - 4} y={H - PAD_B + 3} textAnchor="end" fontSize="9" fill="var(--muted)">0</text>
          {days.map((d, i) => {
            const x = PAD_L + i * slotW + 0.5;
            const okH = (d.okRuns / maxRuns) * plotH;
            const errH = (d.errorRuns / maxRuns) * plotH;
            const okY = H - PAD_B - okH;
            const errY = okY - errH;
            return (
              <g key={d.date}>
                <title>{`${d.date}: ${d.totalRuns} runs (${d.okRuns} ok, ${d.errorRuns} err)`}</title>
                {okH > 0 && <rect x={x} y={okY} width={barW} height={okH} fill="var(--ok)" rx="1" />}
                {errH > 0 && <rect x={x} y={errY} width={barW} height={errH} fill="var(--err)" rx="1" />}
              </g>
            );
          })}
          <text x={PAD_L} y={H - 5} fontSize="9" fill="var(--muted)">{days[0]?.date}</text>
          <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{days[days.length - 1]?.date}</text>
        </svg>
      )}
    </div>
  );
}

function SpendTrendCard({ days }: { readonly days: readonly OpsDailyTrendPoint[] }): ReactElement {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxUsd = Math.max(1, ...days.map((d) => d.estimatedUsd));
  const totalUsd = days.reduce((acc, d) => acc + d.estimatedUsd, 0);
  const slotW = days.length > 0 ? plotW / days.length : plotW;
  const barW = Math.max(2, slotW - 1.5);
  return (
    <div className="trend-card">
      <div className="trend-head">
        <span className="kpi-label">Daily Agent Est. API-Equiv. $ (30d)</span>
        <span className="mono">${totalUsd.toFixed(2)}</span>
      </div>
      {days.length === 0 ? (
        <p className="meta">No spend history recorded yet.</p>
      ) : (
        <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="30-day estimated USD trend">
          <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <text x={PAD_L - 4} y={PAD_T + 4} textAnchor="end" fontSize="9" fill="var(--muted)">${maxUsd.toFixed(0)}</text>
          <text x={PAD_L - 4} y={H - PAD_B + 3} textAnchor="end" fontSize="9" fill="var(--muted)">$0</text>
          {days.map((d, i) => {
            const x = PAD_L + i * slotW + 0.5;
            const h = (d.estimatedUsd / maxUsd) * plotH;
            return (
              <rect key={d.date} x={x} y={H - PAD_B - h} width={barW} height={h} fill="var(--accent)" rx="1">
                <title>{`${d.date}: $${d.estimatedUsd.toFixed(2)} (${d.totalTokens.toLocaleString("en-US")} tokens)`}</title>
              </rect>
            );
          })}
          <text x={PAD_L} y={H - 5} fontSize="9" fill="var(--muted)">{days[0]?.date}</text>
          <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{days[days.length - 1]?.date}</text>
        </svg>
      )}
    </div>
  );
}

export function OpsHarnessTrendSection({
  days,
}: {
  readonly days: readonly OpsDailyTrendPoint[];
}): ReactElement {
  return (
    <div className="trend-grid">
      <RunsTrendCard days={days} />
      <SpendTrendCard days={days} />
    </div>
  );
}
