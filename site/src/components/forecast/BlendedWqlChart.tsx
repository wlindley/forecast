import { useId, type ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { buildBaselineAreaPath } from "./exceedanceVisuals";
import { formatPersistenceDelta, formatWqlPct } from "./formatters";
import type { ForecastWindow } from "./headroomModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";
import type { BlendedWqlBucket } from "./wqlModel";

const SVG_W = 720;
const SVG_H = 264;
const PAD_L = 56;
const PAD_R = 14;
const UPPER_TOP = 18;
const UPPER_BOT = 152;
const LOWER_LABEL_Y = 166;
const LOWER_TOP = 178;
const LOWER_BOT = 236;

export interface BlendedWqlChartProps {
  readonly buckets: readonly BlendedWqlBucket[];
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly win: ForecastWindow;
  readonly persistenceWqlPct: number | null;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

interface WqlChartScale {
  readonly xOf: (idx: number) => number;
  readonly yWql: (val: number) => number;
  readonly yCount: (count: number) => number;
  readonly yPers: number | null;
  readonly wqlTicks: readonly number[];
  readonly maxWqlY: number;
  readonly countTicks: readonly number[];
  readonly barW: number;
}

function buildCountTicks(maxSeries: number): readonly number[] {
  if (maxSeries <= 3) return Array.from({ length: maxSeries + 1 }, (_, i) => i);
  return [0, Math.round(maxSeries / 2), maxSeries];
}

function formatWqlTick(tv: number, maxY: number): string {
  if (maxY >= 10) return `${tv.toFixed(0)}%`;
  if (maxY >= 1) return `${tv.toFixed(1)}%`;
  if (maxY >= 0.05) return `${tv.toFixed(2)}%`;
  return `${tv.toFixed(3)}%`;
}

function buildWqlScale(buckets: readonly BlendedWqlBucket[], persistenceWqlPct: number | null): WqlChartScale {
  const hasPers = persistenceWqlPct !== null && Number.isFinite(persistenceWqlPct);
  const rawMax = Math.max(0.01, ...buckets.map((b) => b.geoMeanWqlPct), hasPers ? persistenceWqlPct! : 0);
  const wqlTicks = computeNiceTicks(0, rawMax, 4);
  const maxWqlY = Math.max(1e-5, wqlTicks[wqlTicks.length - 1]);
  const plotW = SVG_W - PAD_L - PAD_R;
  const denom = Math.max(1, buckets.length - 1);
  const maxSeries = Math.max(1, ...buckets.map((b) => b.seriesCount));
  const yWql = (v: number): number => UPPER_BOT - Math.max(0, Math.min(1, v / maxWqlY)) * (UPPER_BOT - UPPER_TOP);
  const yCount = (c: number): number => LOWER_BOT - Math.max(0, Math.min(1, c / maxSeries)) * (LOWER_BOT - LOWER_TOP);
  return {
    xOf: (i) => PAD_L + (i / denom) * plotW,
    yWql, yCount, yPers: hasPers ? yWql(persistenceWqlPct!) : null,
    wqlTicks, maxWqlY, countTicks: buildCountTicks(maxSeries),
    barW: Math.max(3.5, Math.min(18, (plotW / Math.max(1, buckets.length)) * 0.62)),
  };
}

function formatBreachSummary(bucket: BlendedWqlBucket): string {
  if (bucket.breachingCount === 0) return `0 / ${bucket.seriesCount} (all within q99.9)`;
  const shown = bucket.breachingLabels.slice(0, 3).join(", ");
  const extra = bucket.breachingLabels.length > 3 ? `, +${bucket.breachingLabels.length - 3}` : "";
  return `${bucket.breachingCount} / ${bucket.seriesCount} (${shown}${extra})`;
}

function WqlReadout({ bucket, win, persistenceWqlPct }: { readonly bucket: BlendedWqlBucket; readonly win: ForecastWindow; readonly persistenceWqlPct: number | null }): ReactElement {
  const hasPers = persistenceWqlPct !== null && Number.isFinite(persistenceWqlPct) && persistenceWqlPct > 0;
  const deltaPct = hasPers ? ((bucket.geoMeanWqlPct - persistenceWqlPct!) / persistenceWqlPct!) * 100 : null;
  const deltaCls = deltaPct === null ? "fc-ro-muted" : (deltaPct <= 0 ? "ro-margin" : "fc-ro-warn");
  const breachCls = bucket.breachingCount >= 2 ? "ro-breach" : (bucket.breachingCount === 1 ? "fc-ro-warn" : "ro-margin");
  return (
    <div className="readout-bar" data-blended-readout="1">
      <div className="readout-lines">
        <div className="readout-l1">{`${formatUtcIso(bucket.tsUtc)} · Suite GeoMean wQL · ${win}`}</div>
        <div className="readout-l2">
          <span>
            Champion GeoMean wQL: <strong className="ro-q">{formatWqlPct(bucket.geoMeanWqlPct)}</strong>
            {deltaPct !== null && <span className={deltaCls}>{` (${formatPersistenceDelta(deltaPct)})`}</span>}
          </span>
          <span>Breaching: <strong className={breachCls}>{formatBreachSummary(bucket)}</strong></span>
        </div>
      </div>
    </div>
  );
}

function WqlPersistenceOverlay({ buckets, scale, persistenceWqlPct, clipId }: { readonly buckets: readonly BlendedWqlBucket[]; readonly scale: WqlChartScale; readonly persistenceWqlPct: number; readonly clipId: string }): ReactElement | null {
  if (scale.yPers === null) return null;
  const hasGain = buckets.length >= 2 && buckets.some((b) => b.geoMeanWqlPct < persistenceWqlPct);
  const gainArea = hasGain ? buildBaselineAreaPath(buckets.map((b, i) => ({ x: scale.xOf(i), y: scale.yWql(b.geoMeanWqlPct) })), scale.yPers) : "";
  const labelY = scale.yPers - 4 < UPPER_TOP + 10 ? scale.yPers + 11 : scale.yPers - 4;
  return (
    <>
      <defs><clipPath id={clipId}><rect x={PAD_L} y={scale.yPers} width={SVG_W - PAD_L - PAD_R} height={Math.max(0, UPPER_BOT - scale.yPers)} /></clipPath></defs>
      {hasGain && gainArea && <path d={gainArea} fill="var(--accent)" fillOpacity="0.10" clipPath={`url(#${clipId})`} data-skill-gain-fill="1" />}
      <line x1={PAD_L} y1={scale.yPers} x2={SVG_W - PAD_R} y2={scale.yPers} stroke="var(--baseline)" strokeWidth="1.5" strokeDasharray="5 3.5" data-persistence-baseline="1" />
      <text x={SVG_W - PAD_R - 4} y={labelY} textAnchor="end" fill="var(--baseline)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="600">{`Persistence ${formatWqlPct(persistenceWqlPct)}`}</text>
    </>
  );
}

function WqlUpperPlot({ buckets, markers, scale, persistenceWqlPct, clipId }: { readonly buckets: readonly BlendedWqlBucket[]; readonly markers: readonly ChartSwitchMarker[]; readonly scale: WqlChartScale; readonly persistenceWqlPct: number | null; readonly clipId: string }): ReactElement {
  const champPath = buckets.map((b, i) => `${i === 0 ? "M" : "L"}${scale.xOf(i).toFixed(1)},${scale.yWql(b.geoMeanWqlPct).toFixed(1)}`).join(" ");
  return (
    <>
      {scale.wqlTicks.map((tv) => (
        <g key={tv}>
          <line x1={PAD_L} y1={scale.yWql(tv)} x2={SVG_W - PAD_R} y2={scale.yWql(tv)} stroke="var(--grid-line)" strokeWidth="1" />
          <text x={PAD_L - 6} y={scale.yWql(tv) + 3.5} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{formatWqlTick(tv, scale.maxWqlY)}</text>
        </g>
      ))}
      {persistenceWqlPct !== null && Number.isFinite(persistenceWqlPct) && (
        <WqlPersistenceOverlay buckets={buckets} scale={scale} persistenceWqlPct={persistenceWqlPct} clipId={clipId} />
      )}
      <path d={champPath} fill="none" stroke="var(--accent)" strokeWidth="2.1" strokeLinejoin="round" strokeLinecap="round" data-blended-wql-line="1" />
      <SwitchMarkerLines markers={markers} topY={UPPER_TOP} bottomY={UPPER_BOT} rightX={SVG_W - PAD_R} showLabels />
      <line x1={PAD_L} y1={UPPER_BOT} x2={SVG_W - PAD_R} y2={UPPER_BOT} stroke="var(--border-soft)" strokeWidth="1" />
    </>
  );
}

function findPeakBreachIdx(buckets: readonly BlendedWqlBucket[]): number {
  let peakIdx = -1;
  let peakVal = 0;
  for (let i = 0; i < buckets.length; i += 1) {
    if (buckets[i].breachingCount > 0 && buckets[i].breachingCount >= peakVal) {
      peakVal = buckets[i].breachingCount;
      peakIdx = i;
    }
  }
  return peakIdx;
}

function BreachCountBars({ buckets, scale, activeIdx }: { readonly buckets: readonly BlendedWqlBucket[]; readonly scale: WqlChartScale; readonly activeIdx: number }): ReactElement {
  const peakIdx = findPeakBreachIdx(buckets);
  return (
    <g data-breach-bars="1">
      {buckets.map((b, i) => {
        if (b.breachingCount <= 0) return null;
        const cx = scale.xOf(i);
        const h = Math.max(3, LOWER_BOT - scale.yCount(b.breachingCount));
        const topY = LOWER_BOT - h;
        const fill = b.breachingCount >= 2 ? "var(--err)" : "var(--warn)";
        return (
          <g key={b.tsUtc}>
            <rect x={(cx - scale.barW / 2).toFixed(1)} y={topY.toFixed(1)} width={scale.barW.toFixed(1)} height={h.toFixed(1)} rx="1.5" fill={fill} opacity={i === activeIdx ? "1" : "0.86"} />
            {i === peakIdx && (
              <text x={cx} y={Math.max(LOWER_TOP + 6, topY - 3)} textAnchor="middle" fill={fill} fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">{String(b.breachingCount)}</text>
            )}
          </g>
        );
      })}
    </g>
  );
}

function BreachCountStrip({ buckets, markers, scale, activeIdx }: { readonly buckets: readonly BlendedWqlBucket[]; readonly markers: readonly ChartSwitchMarker[]; readonly scale: WqlChartScale; readonly activeIdx: number }): ReactElement {
  return (
    <>
      <text x={PAD_L} y={LOWER_LABEL_Y} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">SIMULTANEOUS SERIES BREACHING q99.9</text>
      {scale.countTicks.map((ct) => (
        <g key={ct}>
          <line x1={PAD_L} y1={scale.yCount(ct)} x2={SVG_W - PAD_R} y2={scale.yCount(ct)} stroke="var(--grid-line)" strokeWidth="1" />
          <text x={PAD_L - 6} y={scale.yCount(ct) + 3.5} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">{String(ct)}</text>
        </g>
      ))}
      <BreachCountBars buckets={buckets} scale={scale} activeIdx={activeIdx} />
      <SwitchMarkerLines markers={markers} topY={LOWER_TOP} bottomY={LOWER_BOT} rightX={SVG_W - PAD_R} showLabels={false} />
    </>
  );
}

function WqlXAxis({ buckets, scale, win, timeZone }: { readonly buckets: readonly BlendedWqlBucket[]; readonly scale: WqlChartScale; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const xIndices = [0, 0.25, 0.5, 0.75, 1]
    .map((f) => Math.round(f * (buckets.length - 1)))
    .filter((idx, pos, arr) => arr.indexOf(idx) === pos);
  return (
    <>
      <line x1={PAD_L} y1={LOWER_BOT} x2={SVG_W - PAD_R} y2={LOWER_BOT} stroke="var(--border)" strokeWidth="1" />
      {xIndices.map((idx, pos) => (
        <text key={`${pos}-${idx}`} x={scale.xOf(idx)} y={SVG_H - 7} textAnchor={pos === 0 ? "start" : pos === xIndices.length - 1 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">
          {formatLocalAxisLabel(buckets[idx].tsUtc, win, timeZone)}
        </text>
      ))}
    </>
  );
}

function WqlChartSvg({ buckets, markers, scale, persistenceWqlPct, activeIdx, win, timeZone }: { readonly buckets: readonly BlendedWqlBucket[]; readonly markers: readonly ChartSwitchMarker[]; readonly scale: WqlChartScale; readonly persistenceWqlPct: number | null; readonly activeIdx: number; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const clipId = useId();
  const ax = scale.xOf(activeIdx);
  const active = buckets[activeIdx];
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="Suite GeoMean wQL over time and simultaneous breach count bars">
      <WqlUpperPlot buckets={buckets} markers={markers} scale={scale} persistenceWqlPct={persistenceWqlPct} clipId={clipId} />
      <BreachCountStrip buckets={buckets} markers={markers} scale={scale} activeIdx={activeIdx} />
      <WqlXAxis buckets={buckets} scale={scale} win={win} timeZone={timeZone} />
      <line x1={ax} y1={UPPER_TOP} x2={ax} y2={LOWER_BOT} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      <circle cx={ax} cy={scale.yWql(active.geoMeanWqlPct)} r="4.4" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.6" />
    </svg>
  );
}

export function BlendedWqlChart({ buckets, timeline, horizonSeconds, win, persistenceWqlPct, scrubIndex, timeZone, onScrubIndex, onScrubLockChange }: BlendedWqlChartProps): ReactElement {
  if (buckets.length === 0) return <div className="fc-status-note">No scored wQL observations available for this horizon window.</div>;
  const activeIdx = Math.max(0, Math.min(buckets.length - 1, scrubIndex));
  const scale = buildWqlScale(buckets, persistenceWqlPct);
  const markers = buildSwitchMarkers(timeline, horizonSeconds, buckets.map((b) => b.tsUtc), PAD_L, SVG_W - PAD_L - PAD_R, timeZone);
  const hasPers = persistenceWqlPct !== null && Number.isFinite(persistenceWqlPct);
  return (
    <div data-chart-mode="blended">
      <WqlReadout bucket={buckets[activeIdx]} win={win} persistenceWqlPct={persistenceWqlPct} />
      <ScrubPlotSurface pointCount={buckets.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Blended Suite GeoMean wQL scrub surface">
        <WqlChartSvg buckets={buckets} markers={markers} scale={scale} persistenceWqlPct={persistenceWqlPct} activeIdx={activeIdx} win={win} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line" />Champion GeoMean wQL</span>
        {hasPers && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--persistence" />Persistence Baseline</span>}
        <span className="fc-legend-item"><span className="fc-legend-bar" />Isolated (1)</span>
        <span className="fc-legend-item"><span className="fc-legend-bar fc-legend-bar--err" />Systemic (2+)</span>
        {markers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
    </div>
  );
}
