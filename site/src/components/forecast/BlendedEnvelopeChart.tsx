import { useId, type ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { buildBaselineAreaPath } from "./exceedanceVisuals";
import { formatMarginPct, formatPowerKw } from "./formatters";
import type { BlendedEnvelopeBucket, ForecastWindow } from "./headroomModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";

const SVG_W = 720;
const SVG_H = 228;
const PAD_L = 52;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 26;

export interface BlendedEnvelopeChartProps {
  readonly buckets: readonly BlendedEnvelopeBucket[];
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly win: ForecastWindow;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

interface EnvelopeScale {
  readonly xOf: (idx: number) => number;
  readonly yOf: (val: number) => number;
  readonly yZero: number;
  readonly yTicks: readonly number[];
  readonly plotBot: number;
}

function buildEnvelopeScale(buckets: readonly BlendedEnvelopeBucket[]): EnvelopeScale {
  const vals = buckets.flatMap((b) => [b.minMarginPct, b.maxMarginPct, 0]);
  const yTicks = computeNiceTicks(Math.min(-6, ...vals), Math.max(2, ...vals), 5);
  const minY = yTicks[0];
  const maxY = yTicks[yTicks.length - 1];
  const plotW = SVG_W - PAD_L - PAD_R;
  const plotH = SVG_H - PAD_T - PAD_B;
  const spanY = Math.max(1e-3, maxY - minY);
  const denom = Math.max(1, buckets.length - 1);
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * plotH;
  return { xOf: (i) => PAD_L + (i / denom) * plotW, yOf, yZero: yOf(0), yTicks, plotBot: SVG_H - PAD_B };
}

function buildBandPoly(
  buckets: readonly BlendedEnvelopeBucket[],
  hi: (b: BlendedEnvelopeBucket) => number,
  lo: (b: BlendedEnvelopeBucket) => number,
  scale: EnvelopeScale,
): string {
  if (buckets.length < 2) return "";
  const top = buckets.map((b, i) => `${scale.xOf(i).toFixed(1)},${scale.yOf(hi(b)).toFixed(1)}`);
  const bot = [...buckets].reverse().map((b, r) => `${scale.xOf(buckets.length - 1 - r).toFixed(1)},${scale.yOf(lo(b)).toFixed(1)}`);
  return [...top, ...bot].join(" ");
}

function buildLine(buckets: readonly BlendedEnvelopeBucket[], pick: (b: BlendedEnvelopeBucket) => number, scale: EnvelopeScale): string {
  return buckets.map((b, i) => `${i === 0 ? "M" : "L"}${scale.xOf(i).toFixed(1)},${scale.yOf(pick(b)).toFixed(1)}`).join(" ");
}

function EnvelopeReadout({ bucket, win }: { readonly bucket: BlendedEnvelopeBucket; readonly win: ForecastWindow }): ReactElement {
  const isBreach = bucket.maxMarginPct > 0;
  const tight = bucket.tightestLabel
    ? `${bucket.tightestLabel} ${formatMarginPct(bucket.maxMarginPct)}${bucket.tightestActualKw !== null ? ` (${formatPowerKw(bucket.tightestActualKw)} / ${formatPowerKw(bucket.tightestForecastKw)})` : ""}`
    : formatMarginPct(bucket.maxMarginPct);
  return (
    <div className="readout-bar" data-blended-readout="1">
      <div className="readout-lines">
        <div className="readout-l1" title="Headroom Margin = (Actual − q99.9) / mean(|Actual|)">{formatUtcIso(bucket.tsUtc)} · Headroom Margin · {win}</div>
        <div className="readout-l2">
          <span>Worst: <strong className={isBreach ? "ro-breach" : "ro-q"}>{tight}</strong></span>
          <span>Median: <span className="fc-ro-muted">{formatMarginPct(bucket.medianMarginPct)}</span></span>
          <span>Range: <span className="fc-ro-muted">{formatMarginPct(bucket.minMarginPct)} to {formatMarginPct(bucket.maxMarginPct)}</span></span>
          <span className={bucket.exceedanceCount > 0 ? "ro-breach" : "ro-margin"}>
            {bucket.exceedanceCount > 0 ? `${bucket.exceedanceCount} breaches` : "0 breaches"} ({bucket.seriesCount} series)
          </span>
        </div>
      </div>
    </div>
  );
}

function EnvelopeGrid({ scale }: { readonly scale: EnvelopeScale }): ReactElement {
  return (
    <>
      <rect x={PAD_L} y={PAD_T} width={SVG_W - PAD_L - PAD_R} height={Math.max(0, scale.yZero - PAD_T)} fill="var(--err-bg)" opacity="0.6" />
      {scale.yTicks.map((tv) => {
        const y = scale.yOf(tv);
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
      <text x={PAD_L + 6} y={Math.max(PAD_T + 10, scale.yZero - 5)} fill="var(--err)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">0% q99.9 BREACH CEILING</text>
    </>
  );
}

function EnvelopeXAxis({ buckets, scale, win, timeZone }: { readonly buckets: readonly BlendedEnvelopeBucket[]; readonly scale: EnvelopeScale; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const xIndices = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (buckets.length - 1)));
  return (
    <>
      {xIndices.map((idx, pos) => (
        <text key={`${pos}-${idx}`} x={scale.xOf(idx)} y={SVG_H - 7} textAnchor={pos === 0 ? "start" : pos === xIndices.length - 1 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">
          {formatLocalAxisLabel(buckets[idx].tsUtc, win, timeZone)}
        </text>
      ))}
    </>
  );
}

function EnvelopeSvg({ buckets, markers, scale, activeIdx, win, timeZone }: { readonly buckets: readonly BlendedEnvelopeBucket[]; readonly markers: readonly ChartSwitchMarker[]; readonly scale: EnvelopeScale; readonly activeIdx: number; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const clipId = useId();
  const outerPoly = buildBandPoly(buckets, (b) => b.maxMarginPct, (b) => b.minMarginPct, scale);
  const iqrPoly = buildBandPoly(buckets, (b) => b.p75MarginPct, (b) => b.p25MarginPct, scale);
  const maxPath = buildLine(buckets, (b) => b.maxMarginPct, scale);
  const maxAreaPath = buildBaselineAreaPath(buckets.map((b, i) => ({ x: scale.xOf(i), y: scale.yOf(b.maxMarginPct) })), scale.yZero);
  const hasBreach = buckets.some((b) => b.maxMarginPct > 0);
  const ax = scale.xOf(activeIdx);
  const active = buckets[activeIdx];
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="Signed-load-safe headroom margin envelope">
      <defs><clipPath id={clipId}><rect x={PAD_L} y={PAD_T - 4} width={SVG_W - PAD_L - PAD_R} height={Math.max(0, scale.yZero - PAD_T + 4)} /></clipPath></defs>
      <EnvelopeGrid scale={scale} />
      {outerPoly && <polygon points={outerPoly} fill="var(--accent-bg)" opacity="0.7" />}
      {iqrPoly && <polygon points={iqrPoly} fill="var(--accent)" opacity="0.16" />}
      <path d={buildLine(buckets, (b) => b.medianMarginPct, scale)} fill="none" stroke="var(--baseline)" strokeWidth="1.6" />
      {hasBreach && maxAreaPath && <path d={maxAreaPath} fill="var(--err)" fillOpacity="0.18" clipPath={`url(#${clipId})`} data-breach-fill="1" />}
      <path d={maxPath} fill="none" stroke="var(--accent)" strokeWidth="2.1" strokeLinejoin="round" />
      {hasBreach && <path d={maxPath} fill="none" stroke="var(--err)" strokeWidth="2.5" strokeLinejoin="round" clipPath={`url(#${clipId})`} />}
      <SwitchMarkerLines markers={markers} topY={PAD_T} bottomY={scale.plotBot} rightX={SVG_W - PAD_R} showLabels />
      <line x1={ax} y1={PAD_T} x2={ax} y2={scale.plotBot} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      <circle cx={ax} cy={scale.yOf(active.maxMarginPct)} r="4.4" fill={active.maxMarginPct > 0 ? "var(--err)" : "var(--accent)"} stroke="var(--panel)" strokeWidth="1.6" />
      <EnvelopeXAxis buckets={buckets} scale={scale} win={win} timeZone={timeZone} />
    </svg>
  );
}

export function BlendedEnvelopeChart({ buckets, timeline, horizonSeconds, win, scrubIndex, timeZone, onScrubIndex, onScrubLockChange }: BlendedEnvelopeChartProps): ReactElement {
  if (buckets.length === 0) return <div className="fc-status-note">No headroom observations available for this horizon window.</div>;
  const activeIdx = Math.max(0, Math.min(buckets.length - 1, scrubIndex));
  const scale = buildEnvelopeScale(buckets);
  const markers = buildSwitchMarkers(timeline, horizonSeconds, buckets.map((b) => b.tsUtc), PAD_L, SVG_W - PAD_L - PAD_R, timeZone);
  return (
    <div data-chart-mode="blended">
      <EnvelopeReadout bucket={buckets[activeIdx]} win={win} />
      <ScrubPlotSurface pointCount={buckets.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Blended headroom envelope scrub surface">
        <EnvelopeSvg buckets={buckets} markers={markers} scale={scale} activeIdx={activeIdx} win={win} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--breach" />0% Breach Ceiling</span>
        <span className="fc-legend-item"><span className="fc-legend-line" />Worst-Series Max</span>
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--median" />Suite Median</span>
        <span className="fc-legend-item"><span className="fc-legend-swatch" />Min–Max &amp; IQR</span>
        <span className="fc-legend-item"><span className="fc-legend-band--breach" />Overshoot (&gt; 0%)</span>
        {markers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
    </div>
  );
}
