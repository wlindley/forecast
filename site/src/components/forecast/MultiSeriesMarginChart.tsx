import type { ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { collectBreachRugXs } from "./exceedanceVisuals";
import { coverageTone, formatBreachRatio, formatMarginPct, formatPowerKw, formatWqlPct } from "./formatters";
import type { ForecastWindow, MultiSeriesSlotValue, MultiSeriesTimeline, SeriesContribution } from "./headroomModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";

const SVG_W = 720;
const SVG_H = 228;
const PAD_L = 52;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 26;

export interface MultiSeriesMarginChartProps {
  readonly timeline: MultiSeriesTimeline;
  readonly forecasterTimeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly win: ForecastWindow;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
  readonly onJumpToSingle: (seriesId: string) => void;
}

function MultiReadout({ tsUtc, slotValues }: { readonly tsUtc: number; readonly slotValues: readonly MultiSeriesSlotValue[] }): ReactElement {
  return (
    <div className="readout-bar" data-multi-readout="1">
      <div className="readout-lines">
        <div className="readout-l1" title="Multi-Series Margin = (Actual − q99.9) / mean(|Actual|) · 0% = Breach Ceiling">{formatUtcIso(tsUtc)} · Multi-Series Margin · 0% ceiling</div>
        <div className="readout-l2">
          {slotValues.map((v) => (
            <span key={v.seriesId} className="fc-ro-item">
              <span className="chip-dot" style={{ background: v.color }} />
              <span>{v.shortLabel}</span>
              <strong className={v.isBreach ? "ro-breach" : ""}>{formatMarginPct(v.marginPct)}</strong>
              <span className="fc-ro-muted">({formatPowerKw(v.actualKw)} / {formatPowerKw(v.forecastKw)})</span>
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

function buildSeriesPath(timeline: MultiSeriesTimeline, seriesIdx: number, xOf: (i: number) => number, yOf: (v: number) => number): string {
  const segs: string[] = [];
  let open = false;
  for (let i = 0; i < timeline.slots.length; i += 1) {
    const val = timeline.slots[i][seriesIdx]?.marginPct ?? null;
    if (val === null) { open = false; continue; }
    segs.push(`${open ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(val).toFixed(1)}`);
    open = true;
  }
  return segs.join(" ");
}

function MultiGrid({ yTicks, yOf, yZero }: { readonly yTicks: readonly number[]; readonly yOf: (v: number) => number; readonly yZero: number }): ReactElement {
  return (
    <>
      <rect x={PAD_L} y={PAD_T} width={SVG_W - PAD_L - PAD_R} height={Math.max(0, yZero - PAD_T)} fill="var(--err-bg)" opacity="0.55" />
      {yTicks.map((tv) => {
        const y = yOf(tv);
        const isZero = tv === 0;
        return (
          <g key={tv}>
            <line x1={PAD_L} y1={y} x2={SVG_W - PAD_R} y2={y} stroke={isZero ? "var(--err)" : "var(--grid-line)"} strokeWidth={isZero ? 1.5 : 1} strokeDasharray={isZero ? "5 3" : undefined} />
            <text x={PAD_L - 6} y={y + 3.5} textAnchor="end" fill={isZero ? "var(--err)" : "var(--muted)"} fontFamily="var(--font-mono)" fontSize="10" fontWeight={isZero ? "700" : "400"}>
              {`${tv > 0 ? "+" : ""}${tv}%`}
            </text>
          </g>
        );
      })}
    </>
  );
}

function MultiMarginSvg({ timeline, markers, activeIdx, win, timeZone }: { readonly timeline: MultiSeriesTimeline; readonly markers: readonly ChartSwitchMarker[]; readonly activeIdx: number; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const yTicks = computeNiceTicks(Math.min(-6, timeline.minMarginPct), Math.max(2, timeline.maxMarginPct), 5);
  const minY = yTicks[0];
  const spanY = Math.max(1e-3, yTicks[yTicks.length - 1] - minY);
  const plotBot = SVG_H - PAD_B;
  const denom = Math.max(1, timeline.timestamps.length - 1);
  const xOf = (i: number): number => PAD_L + (i / denom) * (SVG_W - PAD_L - PAD_R);
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * (plotBot - PAD_T);
  const ax = xOf(activeIdx);
  const rugXs = collectBreachRugXs(timeline.slots.flatMap((row, t) => (row.some((c) => c.isBreach || (c.marginPct !== null && c.marginPct > 0)) ? [xOf(t)] : [])));
  const xIndices = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (timeline.timestamps.length - 1)));
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="Multi-series signed headroom margin overlay">
      <MultiGrid yTicks={yTicks} yOf={yOf} yZero={yOf(0)} />
      {timeline.seriesMeta.map((m, i) => <path key={m.seriesId} d={buildSeriesPath(timeline, i, xOf, yOf)} fill="none" stroke={m.color} strokeWidth="2" strokeDasharray={m.dash || undefined} strokeLinejoin="round" />)}
      {rugXs.length > 0 && <g data-breach-rug="1">{rugXs.map((rx, idx) => <line key={idx} x1={rx} y1={plotBot + 1} x2={rx} y2={plotBot + 5} stroke="var(--err)" strokeWidth="1.5" />)}</g>}
      <SwitchMarkerLines markers={markers} topY={PAD_T} bottomY={plotBot} rightX={SVG_W - PAD_R} showLabels />
      <line x1={ax} y1={PAD_T} x2={ax} y2={plotBot} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      {timeline.slots[activeIdx]?.map((c) => c.marginPct !== null ? <circle key={`a-${c.seriesId}`} cx={ax} cy={yOf(c.marginPct)} r="4" fill={c.isBreach ? "var(--err)" : c.color} stroke="var(--panel)" strokeWidth="1.5" /> : null)}
      {xIndices.map((idx, pos) => (
        <text key={`${pos}-${idx}`} x={xOf(idx)} y={SVG_H - 7} textAnchor={pos === 0 ? "start" : pos === xIndices.length - 1 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">
          {formatLocalAxisLabel(timeline.timestamps[idx], win, timeZone)}
        </text>
      ))}
    </svg>
  );
}

export function ContributionStrip({ contributions, onJumpToSingle }: { readonly contributions: readonly SeriesContribution[]; readonly onJumpToSingle: (seriesId: string) => void }): ReactElement {
  return (
    <div className="contrib-strip" data-contrib-strip="1">
      {contributions.map((c) => {
        const tone = coverageTone(c.coveragePct);
        return (
          <div key={c.seriesId} className="contrib-pill">
            <div className="fc-contrib-left">
              <div className="fc-contrib-name"><span className="chip-dot" style={{ background: c.color }} /><span className="fc-trunc" title={c.label}>{c.shortLabel}</span></div>
              <div className="fc-contrib-meta">Peak {formatPowerKw(c.peakLoadKw)} · wQL {formatWqlPct(c.wqlPct)} · <span className={tone !== "ok" ? `bkpi-s ${tone}` : ""}>{formatBreachRatio(c.breaches, c.slots, c.abstainedSlots, true)}</span></div>
            </div>
            <button type="button" className="contrib-jump" onClick={() => onJumpToSingle(c.seriesId)}>Single →</button>
          </div>
        );
      })}
    </div>
  );
}

export function MultiSeriesMarginChart({ timeline, forecasterTimeline, horizonSeconds, win, scrubIndex, timeZone, onScrubIndex, onScrubLockChange, onJumpToSingle }: MultiSeriesMarginChartProps): ReactElement {
  if (timeline.timestamps.length === 0) {
    return (
      <div data-chart-mode="multi">
        <div className="fc-status-note">Loading selected series traces for multi-series margin comparison…</div>
        <ContributionStrip contributions={timeline.contributions} onJumpToSingle={onJumpToSingle} />
      </div>
    );
  }
  const activeIdx = Math.max(0, Math.min(timeline.timestamps.length - 1, scrubIndex));
  const markers = buildSwitchMarkers(forecasterTimeline, horizonSeconds, timeline.timestamps, PAD_L, SVG_W - PAD_L - PAD_R, timeZone);
  return (
    <div data-chart-mode="multi">
      <MultiReadout tsUtc={timeline.timestamps[activeIdx]} slotValues={timeline.slots[activeIdx]} />
      <ScrubPlotSurface pointCount={timeline.timestamps.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Multi-series headroom margin scrub surface">
        <MultiMarginSvg timeline={timeline} markers={markers} activeIdx={activeIdx} win={win} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--breach" />0% Breach Ceiling</span>
        <span className="fc-legend-item"><span className="fc-legend-rug" />Breach rug (&gt; 0%)</span>
        {markers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
      <ContributionStrip contributions={timeline.contributions} onJumpToSingle={onJumpToSingle} />
    </div>
  );
}
