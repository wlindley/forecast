import { useState, type ReactElement } from "react";
import type { OpsDailyTrendPoint } from "../../data/opsHarnessTypes";
import { FullscreenModal } from "../FullscreenModal";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { formatOpsTokens } from "./opsModels";

const W = 460;
const H = 136;
const PAD_L = 40;
const PAD_R = 10;
const PAD_T = 14;
const PAD_B = 22;

function RunsBarSvg({ days, activeIdx }: { readonly days: readonly OpsDailyTrendPoint[]; readonly activeIdx: number }): ReactElement {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxRuns = Math.max(1, ...days.map((d) => d.totalRuns));
  const step = plotW / Math.max(1, days.length);
  const bw = Math.max(3, step - 2);
  const sx = PAD_L + activeIdx * step + step / 2;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="30-day daily agent runs chart">
      <line x1={PAD_L} y1={PAD_T + plotH} x2={W - PAD_R} y2={PAD_T + plotH} stroke="var(--border)" />
      <text x={PAD_L - 4} y={PAD_T + 5} textAnchor="end" fontSize="9.5" fill="var(--muted)">{maxRuns}</text>
      <text x={PAD_L - 4} y={PAD_T + plotH + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">0</text>
      {days.map((d, i) => {
        const x = PAD_L + i * step + (step - bw) / 2;
        const okH = (d.okRuns / maxRuns) * plotH;
        const errH = (d.errorRuns / maxRuns) * plotH;
        return (
          <g key={d.date} opacity={i === activeIdx ? "1" : "0.6"}>
            {okH > 0 && <rect x={x} y={PAD_T + plotH - okH} width={bw} height={okH} fill="var(--accent)" rx="1" />}
            {errH > 0 && <rect x={x} y={PAD_T + plotH - okH - errH} width={bw} height={errH} fill="var(--err)" rx="1" />}
          </g>
        );
      })}
      <line x1={sx} y1={PAD_T} x2={sx} y2={PAD_T + plotH} stroke="var(--text)" strokeWidth="1" strokeDasharray="3 2" />
      <text x={PAD_L} y={H - 5} fontSize="9.5" fill="var(--muted)">{days[0]?.date}</text>
      <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9.5" fill="var(--muted)">{days[days.length - 1]?.date}</text>
    </svg>
  );
}

function SpendBarSvg({ days, activeIdx }: { readonly days: readonly OpsDailyTrendPoint[]; readonly activeIdx: number }): ReactElement {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxUsd = Math.max(1, ...days.map((d) => d.estimatedUsd));
  const step = plotW / Math.max(1, days.length);
  const bw = Math.max(3, step - 2);
  const sx = PAD_L + activeIdx * step + step / 2;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="30-day daily estimated API-equivalent USD chart">
      <line x1={PAD_L} y1={PAD_T + plotH} x2={W - PAD_R} y2={PAD_T + plotH} stroke="var(--border)" />
      <text x={PAD_L - 4} y={PAD_T + 5} textAnchor="end" fontSize="9.5" fill="var(--muted)">${Math.ceil(maxUsd)}</text>
      <text x={PAD_L - 4} y={PAD_T + plotH + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">$0</text>
      {days.map((d, i) => (
        <rect key={d.date} x={PAD_L + i * step + (step - bw) / 2} y={PAD_T + plotH - (d.estimatedUsd / maxUsd) * plotH} width={bw} height={(d.estimatedUsd / maxUsd) * plotH} fill="var(--model-b)" opacity={i === activeIdx ? "1" : "0.6"} rx="1" />
      ))}
      <line x1={sx} y1={PAD_T} x2={sx} y2={PAD_T + plotH} stroke="var(--text)" strokeWidth="1" strokeDasharray="3 2" />
      <text x={PAD_L} y={H - 5} fontSize="9.5" fill="var(--muted)">{days[0]?.date}</text>
      <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9.5" fill="var(--muted)">{days[days.length - 1]?.date}</text>
    </svg>
  );
}

function OpsTrendCard({
  title,
  readout,
  scopeNote,
  expandLabel,
  days,
  activeIdx,
  ariaLabel,
  onScrub,
  onExpand,
  onScrubLockChange,
  svg,
}: {
  readonly title: string;
  readonly readout: ReactElement;
  readonly scopeNote: string;
  readonly expandLabel: string;
  readonly days: readonly OpsDailyTrendPoint[];
  readonly activeIdx: number;
  readonly ariaLabel: string;
  readonly onScrub: (i: number) => void;
  readonly onExpand: () => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
  readonly svg: ReactElement;
}): ReactElement {
  return (
    <section className="chart-card">
      <div className="readout-bar">
        <div className="readout-lines">
          <div className="readout-l1">{title}</div>
          <div className="readout-l2">{readout}</div>
        </div>
        <button type="button" className="expand-btn" onClick={onExpand} aria-label={expandLabel}>⤢</button>
      </div>
      {days.length > 0 && (
        <ScrubPlotSurface pointCount={days.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={W} activeIndex={activeIdx} onScrubIndex={onScrub} onScrubLockChange={onScrubLockChange} ariaLabel={ariaLabel}>
          {svg}
        </ScrubPlotSurface>
      )}
      <div className="scope-note">{scopeNote}</div>
    </section>
  );
}

export function SyncedOpsTrendCharts({
  days,
  onScrubLockChange,
}: {
  readonly days: readonly OpsDailyTrendPoint[];
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [scrubIdx, setScrubIdx] = useState(Math.max(0, days.length - 1));
  const [fsMode, setFsMode] = useState<"runs" | "spend" | null>(null);
  const clamped = Math.max(0, Math.min(Math.max(0, days.length - 1), scrubIdx));
  const active = days[clamped];
  const totalRuns30d = days.reduce((acc, d) => acc + d.totalRuns, 0);
  const totalUsd30d = days.reduce((acc, d) => acc + d.estimatedUsd, 0);
  const runsReadout = active ? <><span className="ro-act">{active.date}</span><span className="ro-q">{active.totalRuns} runs</span><span className="meta">({active.okRuns} ok · {active.errorRuns} err)</span></> : <span className="meta">No 30d run history</span>;
  const spendReadout = active ? <><span className="ro-act">{active.date}</span><span className="ro-b">${active.estimatedUsd.toFixed(2)}</span><span className="meta">{formatOpsTokens(active.totalTokens)} tok</span></> : <span className="meta">No 30d spend history</span>;
  return (
    <div className="two-up-grid" data-synced-ops-charts="1">
      <OpsTrendCard title={`Daily Agent Runs (30d · ${totalRuns30d} total)`} readout={runsReadout} scopeNote="Synced X-axis · Scope: Issue-Agent & PR Shepherd daily runs." expandLabel="Expand daily runs chart" days={days} activeIdx={clamped} ariaLabel="30d daily runs scrub" onScrub={setScrubIdx} onExpand={() => setFsMode("runs")} onScrubLockChange={onScrubLockChange} svg={<RunsBarSvg days={days} activeIdx={clamped} />} />
      <OpsTrendCard title={`Daily Est. API-Equiv. $ (30d · $${totalUsd30d.toFixed(2)})`} readout={spendReadout} scopeNote="Scope: Issue-Agent & Shepherd (KPI above also includes Code Review)." expandLabel="Expand daily spend chart" days={days} activeIdx={clamped} ariaLabel="30d daily spend scrub" onScrub={setScrubIdx} onExpand={() => setFsMode("spend")} onScrubLockChange={onScrubLockChange} svg={<SpendBarSvg days={days} activeIdx={clamped} />} />
      <FullscreenModal open={fsMode !== null} title={fsMode === "runs" ? "30d Daily Agent Runs" : "30d Daily Est. API-Equiv. $"} subtitle="Synced X-axis · Issue-Agent & Shepherd" onClose={() => setFsMode(null)}>
        {days.length > 0 && (
          <ScrubPlotSurface pointCount={days.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={W} activeIndex={clamped} onScrubIndex={setScrubIdx} onScrubLockChange={onScrubLockChange} ariaLabel="Fullscreen ops trend scrub">
            {fsMode === "runs" ? <RunsBarSvg days={days} activeIdx={clamped} /> : <SpendBarSvg days={days} activeIdx={clamped} />}
          </ScrubPlotSurface>
        )}
      </FullscreenModal>
    </div>
  );
}
