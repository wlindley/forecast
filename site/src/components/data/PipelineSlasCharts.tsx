import { useState, type ReactElement } from "react";
import type {
  HistoryPoint,
  PipelineBackupsPayload,
  PipelineDailyCompletenessSeries,
  PipelineSourceHealth,
} from "../../data/types";
import { formatUtcIso } from "../../data/timeFormat";
import { FullscreenModal } from "../FullscreenModal";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import {
  autoZoomCompletenessBounds,
  extractBackupHistory,
  formatPipelineDuration,
  pipelinePillClass,
  statusGlyph,
  type BackupHistoryRow,
} from "./dataModels";

const CHART_W = 460;
const CHART_H = 148;
const PAD_L = 42;
const PAD_R = 12;
const PAD_T = 14;
const PAD_B = 24;

function linePath(pts: readonly { readonly x: number; readonly y: number }[]): string {
  return pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
}

function MiniCompletenessSpark({ series, isErr }: { readonly series: PipelineDailyCompletenessSeries | undefined; readonly isErr: boolean }): ReactElement {
  const days = series?.days ?? [];
  if (days.length === 0) return <p className="meta">Awaiting daily completeness points.</p>;
  const [yMin, yMax] = autoZoomCompletenessBounds(days);
  const plotW = 222;
  const plotH = 38;
  const pts = days.map((d, i) => ({
    x: days.length <= 1 ? 32 + plotW / 2 : 32 + (i / (days.length - 1)) * plotW,
    y: 6 + (1 - (Math.max(yMin, Math.min(yMax, d.completenessPct)) - yMin) / Math.max(1, yMax - yMin)) * plotH,
  }));
  return (
    <svg viewBox="0 0 260 52" className="trend-svg" aria-hidden="true">
      <line x1="32" y1="6" x2="254" y2="6" stroke="var(--grid-line)" />
      <line x1="32" y1="44" x2="254" y2="44" stroke="var(--grid-line)" />
      <text x="28" y="12" textAnchor="end" fontSize="9" fill="var(--muted)">{yMax}%</text>
      <text x="28" y="44" textAnchor="end" fontSize="9" fill="var(--muted)">{yMin}%</text>
      <path d={linePath(pts)} fill="none" stroke={isErr ? "var(--err)" : "var(--ok)"} strokeWidth="1.8" />
    </svg>
  );
}

function SourceSummaryCard({
  src,
  series,
  focused,
  onSelect,
}: {
  readonly src: PipelineSourceHealth;
  readonly series: PipelineDailyCompletenessSeries | undefined;
  readonly focused: boolean;
  readonly onSelect: (id: string) => void;
}): ReactElement {
  const isErr = src.healthStatus === "stale" || src.healthStatus === "warn";
  return (
    <button type="button" className={`sm-card ${focused ? "focused" : ""} ${src.healthStatus === "stale" ? "degraded" : ""}`} onClick={() => onSelect(src.sourceId)}>
      <div className="sm-top">
        <span className="sm-horizon">{src.displayName}</span>
        <span className={pipelinePillClass(src.healthStatus)}>{statusGlyph(src.healthStatus)} {formatPipelineDuration(src.lagSeconds)}</span>
      </div>
      <div className="sm-metrics">
        <span>24h <strong>{src.completeness["24h"].completenessPct.toFixed(1)}%</strong> · 30d <strong>{src.completeness["30d"].completenessPct.toFixed(1)}%</strong></span>
        <span className="meta">SLA {formatPipelineDuration(src.warnAfterSeconds)} / {formatPipelineDuration(src.staleAfterSeconds)}</span>
      </div>
      <MiniCompletenessSpark series={series} isErr={isErr} />
      <div className="sm-footer">
        <span>30d auto-zoomed completeness</span>
        <span>{src.latestUtc === null ? "—" : formatUtcIso(src.latestUtc)}</span>
      </div>
    </button>
  );
}

export function SourceSummaryDeck({
  sources,
  dailySeries,
  selectedId,
  onSelect,
}: {
  readonly sources: readonly PipelineSourceHealth[];
  readonly dailySeries: readonly PipelineDailyCompletenessSeries[];
  readonly selectedId: string;
  readonly onSelect: (id: string) => void;
}): ReactElement {
  const seriesMap = new Map(dailySeries.map((s) => [s.sourceId, s]));
  return (
    <div className="source-summary-deck desktop-only-grid" data-source-summary-deck="1">
      {sources.map((src) => (
        <SourceSummaryCard key={src.sourceId} src={src} series={seriesMap.get(src.sourceId)} focused={selectedId === src.sourceId} onSelect={onSelect} />
      ))}
    </div>
  );
}

function ScrubMarkerSvg({ x, y, top, bottom }: { readonly x: number; readonly y: number; readonly top: number; readonly bottom: number }): ReactElement {
  return (
    <>
      <line x1={x} y1={top} x2={x} y2={bottom} stroke="var(--text)" strokeWidth="1" strokeDasharray="3 2" />
      <circle cx={x} cy={y} r="4" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.5" />
    </>
  );
}

function CompletenessSvg({ series, activeIndex }: { readonly series: PipelineDailyCompletenessSeries; readonly activeIndex: number }): ReactElement {
  const days = series.days;
  const [yMin, yMax] = autoZoomCompletenessBounds(days);
  const plotW = CHART_W - PAD_L - PAD_R;
  const plotH = CHART_H - PAD_T - PAD_B;
  const coords = days.map((d, i) => ({
    x: days.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (i / (days.length - 1)) * plotW,
    y: PAD_T + plotH - ((Math.max(yMin, Math.min(yMax, d.completenessPct)) - yMin) / Math.max(1, yMax - yMin)) * plotH,
    d,
  }));
  const active = coords[Math.max(0, Math.min(coords.length - 1, activeIndex))];
  return (
    <svg viewBox={`0 0 ${CHART_W} ${CHART_H}`} role="img" aria-label={`${series.displayName} 30-day completeness chart`}>
      <line x1={PAD_L} y1={PAD_T} x2={CHART_W - PAD_R} y2={PAD_T} stroke="var(--grid-line)" />
      <line x1={PAD_L} y1={PAD_T + plotH} x2={CHART_W - PAD_R} y2={PAD_T + plotH} stroke="var(--border)" />
      <text x={PAD_L - 5} y={PAD_T + 4} textAnchor="end" fontSize="9.5" fill="var(--muted)">{yMax}%</text>
      <text x={PAD_L - 5} y={PAD_T + plotH + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">{yMin}%</text>
      <path d={linePath(coords)} fill="none" stroke="var(--accent)" strokeWidth="2" />
      {coords.map((c) => <circle key={c.d.date} cx={c.x} cy={c.y} r="2.2" fill={c.d.completenessPct < 98 ? "var(--warn)" : "var(--accent)"} />)}
      {active && <ScrubMarkerSvg x={active.x} y={active.y} top={PAD_T} bottom={PAD_T + plotH} />}
      <text x={PAD_L} y={CHART_H - 6} fontSize="9.5" fill="var(--muted)">{days[0]?.date}</text>
      <text x={CHART_W - PAD_R} y={CHART_H - 6} textAnchor="end" fontSize="9.5" fill="var(--muted)">{days[days.length - 1]?.date}</text>
    </svg>
  );
}

function ScrubbableCompletenessCard({
  series,
  onScrubLockChange,
}: {
  readonly series: PipelineDailyCompletenessSeries;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [idx, setIdx] = useState(Math.max(0, series.days.length - 1));
  const [fsOpen, setFsOpen] = useState(false);
  const clamped = Math.max(0, Math.min(Math.max(0, series.days.length - 1), idx));
  const active = series.days[clamped];
  const [yMin, yMax] = autoZoomCompletenessBounds(series.days);
  const plot = (
    <ScrubPlotSurface pointCount={series.days.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={CHART_W} activeIndex={clamped} onScrubIndex={setIdx} onScrubLockChange={onScrubLockChange} ariaLabel={`${series.displayName} 30d completeness scrub`}>
      <CompletenessSvg series={series} activeIndex={clamped} />
    </ScrubPlotSurface>
  );
  return (
    <section className="chart-card">
      <div className="readout-bar">
        <div className="readout-lines">
          <div className="readout-l1">{series.displayName} · 30d Completeness ({yMin}–{yMax}% zoom)</div>
          <div className="readout-l2">
            {active ? <><span className="ro-act">{active.date}</span><span className="ro-q">{active.completenessPct.toFixed(2)}%</span><span className="meta">{active.validSlots}/{active.expectedSlots} slots</span></> : <span className="meta">Awaiting daily completeness points</span>}
          </div>
        </div>
        <button type="button" className="expand-btn" onClick={() => setFsOpen(true)} aria-label={`Expand ${series.displayName} completeness chart`}>⤢</button>
      </div>
      {series.days.length > 0 && plot}
      <FullscreenModal open={fsOpen} title={`${series.displayName} — 30d Completeness`} subtitle={`Auto-zoom ${yMin}%–${yMax}%`} onClose={() => setFsOpen(false)}>{plot}</FullscreenModal>
    </section>
  );
}

function BackupFreshnessSvg({
  rows,
  warnHours,
  staleHours,
  activeIndex,
}: {
  readonly rows: readonly BackupHistoryRow[];
  readonly warnHours: number;
  readonly staleHours: number;
  readonly activeIndex: number;
}): ReactElement {
  const plotW = CHART_W - PAD_L - PAD_R;
  const plotH = CHART_H - PAD_T - PAD_B;
  const maxY = Math.max(staleHours * 1.1, warnHours * 1.2, ...rows.map((r) => r.hours), 12);
  const yAt = (hrs: number): number => PAD_T + plotH - (Math.max(0, hrs) / maxY) * plotH;
  const coords = rows.map((r, i) => ({ x: rows.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (i / (rows.length - 1)) * plotW, y: yAt(r.hours), r }));
  const active = coords[Math.max(0, Math.min(coords.length - 1, activeIndex))];
  return (
    <svg viewBox={`0 0 ${CHART_W} ${CHART_H}`} role="img" aria-label="Backup freshness age trend chart">
      <line x1={PAD_L} y1={PAD_T + plotH} x2={CHART_W - PAD_R} y2={PAD_T + plotH} stroke="var(--border)" />
      <line x1={PAD_L} y1={yAt(warnHours)} x2={CHART_W - PAD_R} y2={yAt(warnHours)} stroke="var(--warn)" strokeWidth="1" strokeDasharray="4 3" />
      <line x1={PAD_L} y1={yAt(staleHours)} x2={CHART_W - PAD_R} y2={yAt(staleHours)} stroke="var(--err)" strokeWidth="1" strokeDasharray="4 3" />
      <text x={PAD_L - 5} y={PAD_T + 4} textAnchor="end" fontSize="9.5" fill="var(--muted)">{Math.ceil(maxY)}h</text>
      <text x={PAD_L - 5} y={PAD_T + plotH + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">0h</text>
      <path d={linePath(coords)} fill="none" stroke="var(--accent)" strokeWidth="2" />
      {coords.map((c, idx) => <circle key={`${c.r.label}-${idx}`} cx={c.x} cy={c.y} r="2.4" fill={c.r.status === "stale" ? "var(--err)" : c.r.status === "warn" ? "var(--warn)" : "var(--ok)"} />)}
      {active && <ScrubMarkerSvg x={active.x} y={active.y} top={PAD_T} bottom={PAD_T + plotH} />}
      <text x={PAD_L} y={CHART_H - 6} fontSize="9.5" fill="var(--muted)">{rows[0]?.label}</text>
      <text x={CHART_W - PAD_R} y={CHART_H - 6} textAnchor="end" fontSize="9.5" fill="var(--muted)">{rows[rows.length - 1]?.label}</text>
    </svg>
  );
}

function ScrubbableBackupChart({
  backups,
  history,
  timeZone,
  onScrubLockChange,
}: {
  readonly backups: PipelineBackupsPayload;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const rows = extractBackupHistory(history, backups.warnAfterSeconds, backups.staleAfterSeconds, timeZone);
  const [idx, setIdx] = useState(Math.max(0, rows.length - 1));
  const [fsOpen, setFsOpen] = useState(false);
  const clamped = Math.max(0, Math.min(Math.max(0, rows.length - 1), idx));
  const active = rows[clamped];
  const warnH = backups.warnAfterSeconds / 3600;
  const staleH = backups.staleAfterSeconds / 3600;
  const plot = (
    <ScrubPlotSurface pointCount={rows.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={CHART_W} activeIndex={clamped} onScrubIndex={setIdx} onScrubLockChange={onScrubLockChange} ariaLabel="Backup age trend scrub">
      <BackupFreshnessSvg rows={rows} warnHours={warnH} staleHours={staleH} activeIndex={clamped} />
    </ScrubPlotSurface>
  );
  return (
    <section className="chart-card">
      <div className="readout-bar">
        <div className="readout-lines">
          <div className="readout-l1">Backup Age Freshness · Warn {warnH.toFixed(0)}h / Stale {staleH.toFixed(0)}h</div>
          <div className="readout-l2">
            {active ? <><span className="ro-act">{active.label}</span><span className={active.status === "stale" ? "ro-breach" : "ro-q"}>{active.hours.toFixed(1)}h</span><span className="meta">{active.status}</span></> : <span className="meta">Awaiting backup freshness history points</span>}
          </div>
        </div>
        <button type="button" className="expand-btn" onClick={() => setFsOpen(true)} aria-label="Expand backup freshness chart">⤢</button>
      </div>
      {rows.length > 0 && plot}
      <FullscreenModal open={fsOpen} title="Backup Freshness History" subtitle={`Warn ${warnH.toFixed(0)}h · Stale ${staleH.toFixed(0)}h`} onClose={() => setFsOpen(false)}>{plot}</FullscreenModal>
    </section>
  );
}

export function PipelineSlasTrendGrid({
  dailySeries,
  backups,
  history,
  timeZone,
  onScrubLockChange,
}: {
  readonly dailySeries: readonly PipelineDailyCompletenessSeries[];
  readonly backups: PipelineBackupsPayload;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  return (
    <div className="two-up-grid">
      {dailySeries.map((series) => (
        <ScrubbableCompletenessCard key={series.sourceId} series={series} onScrubLockChange={onScrubLockChange} />
      ))}
      <ScrubbableBackupChart backups={backups} history={history} timeZone={timeZone} onScrubLockChange={onScrubLockChange} />
    </div>
  );
}
