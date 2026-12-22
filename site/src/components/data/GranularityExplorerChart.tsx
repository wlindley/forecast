import { useState, type ReactElement } from "react";
import type { GranularityTraceGrid, GranularityWindowKey } from "../../data/granularityTypes";
import { FullscreenModal } from "../FullscreenModal";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import {
  buildOverlayChartModel,
  buildSvgPath,
  type AlignedPoint,
  type OverlayAlign,
  type OverlayChartModel,
  type OverlayScale,
  type OverlaySeriesInput,
} from "../granularityChartModel";

const W = 720;
const H = 220;
const PAD_L = 52;
const PAD_R = 52;
const PAD_T = 18;
const PAD_B = 28;

export function formatOverlayVal(v: number, scale: OverlayScale): string {
  if (scale === "p50") return `${v.toFixed(2)}×`;
  if (scale === "zscore") return `${v >= 0 ? "+" : ""}${v.toFixed(2)}σ`;
  const a = Math.abs(v);
  if (a >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (a >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
  return a >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function formatEpoch(epochSec: number, withTime: boolean): string {
  const iso = new Date(epochSec * 1000).toISOString();
  return withTime ? `${iso.slice(5, 10)} ${iso.slice(11, 16)}` : iso.slice(5, 10);
}

function ticksBetween(lo: number, hi: number, count: number): readonly number[] {
  const out: number[] = [];
  for (let i = 0; i <= count; i += 1) out.push(lo + ((hi - lo) * i) / count);
  return out;
}

function nearestAligned(points: readonly AlignedPoint[], epoch: number): AlignedPoint | null {
  let best: AlignedPoint | null = null;
  let dist = Infinity;
  for (const pt of points) {
    if (pt.y === null) continue;
    const d = Math.abs(pt.xEpoch - epoch);
    if (d < dist) { dist = d; best = pt; }
  }
  return best;
}

function OverlayAxesSvg({
  model,
  scale,
  xAt,
  yAt,
  y2At,
}: {
  readonly model: OverlayChartModel;
  readonly scale: OverlayScale;
  readonly xAt: (x: number) => number;
  readonly yAt: (y: number) => number;
  readonly y2At: (y: number) => number;
}): ReactElement {
  const yTicks = ticksBetween(model.yMin, model.yMax, 4);
  const y2Ticks = scale === "raw" ? ticksBetween(model.y2Min, model.y2Max, 4) : [];
  const xTicks = ticksBetween(model.xMin, model.xMax, 4);
  const refLine = scale === "p50" && model.yMin < 1 && model.yMax > 1 ? 1 : scale === "zscore" && model.yMin < 0 && model.yMax > 0 ? 0 : null;
  return (
    <>
      {yTicks.map((v, i) => (
        <g key={`y-${i}`}>
          <line x1={PAD_L} y1={yAt(v)} x2={W - PAD_R} y2={yAt(v)} stroke="var(--grid-line)" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={PAD_L - 6} y={yAt(v) + 3} textAnchor="end" fontSize="9.5" fill={scale === "raw" ? "var(--series-0)" : "var(--muted)"}>{formatOverlayVal(v, scale)}</text>
        </g>
      ))}
      {y2Ticks.map((v, i) => <text key={`y2-${i}`} x={W - PAD_R + 6} y={y2At(v) + 3} textAnchor="start" fontSize="9.5" fill="var(--series-1)">{formatOverlayVal(v, "raw")}</text>)}
      {refLine !== null && <line x1={PAD_L} y1={yAt(refLine)} x2={W - PAD_R} y2={yAt(refLine)} stroke="var(--muted)" strokeDasharray="4 3" />}
      {xTicks.map((t, i) => (
        <text key={`x-${i}`} x={xAt(t)} y={H - 8} textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"} fontSize="9.5" fill="var(--muted)">{formatEpoch(t, false)}</text>
      ))}
    </>
  );
}

function OverlayPlotSvg({ model, scale, scrubEpoch }: { readonly model: OverlayChartModel; readonly scale: OverlayScale; readonly scrubEpoch: number }): ReactElement {
  const xAt = (x: number): number => PAD_L + ((x - model.xMin) / Math.max(1, model.xMax - model.xMin)) * (W - PAD_L - PAD_R);
  const yAt = (y: number): number => H - PAD_B - ((y - model.yMin) / Math.max(1e-9, model.yMax - model.yMin)) * (H - PAD_T - PAD_B);
  const y2At = (y: number): number => H - PAD_B - ((y - model.y2Min) / Math.max(1e-9, model.y2Max - model.y2Min)) * (H - PAD_T - PAD_B);
  const refPath = buildSvgPath(model.refPoints, xAt, yAt);
  const tgtPath = buildSvgPath(model.tgtPoints, xAt, scale === "raw" ? y2At : yAt);
  const refPt = nearestAligned(model.refPoints, scrubEpoch);
  const tgtPt = nearestAligned(model.tgtPoints, scrubEpoch);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Normalized load overlay chart">
      <OverlayAxesSvg model={model} scale={scale} xAt={xAt} yAt={yAt} y2At={y2At} />
      {refPath && <path d={refPath} fill="none" stroke="var(--series-0)" strokeWidth="1.8" data-series="ref" />}
      {tgtPath && <path d={tgtPath} fill="none" stroke="var(--series-1)" strokeWidth="1.8" data-series="tgt" />}
      <line x1={xAt(scrubEpoch)} y1={PAD_T} x2={xAt(scrubEpoch)} y2={H - PAD_B} stroke="var(--text)" strokeWidth="1" strokeDasharray="3 2" />
      {refPt && refPt.y !== null && <circle cx={xAt(refPt.xEpoch)} cy={yAt(refPt.y)} r="3.5" fill="var(--series-0)" />}
      {tgtPt && tgtPt.y !== null && <circle cx={xAt(tgtPt.xEpoch)} cy={(scale === "raw" ? y2At : yAt)(tgtPt.y)} r="3.5" fill="var(--series-1)" />}
    </svg>
  );
}

function OverlayReadoutBar({
  scrubEpoch,
  align,
  windowKey,
  scale,
  refSeries,
  tgtSeries,
  refPt,
  tgtPt,
  onExpand,
}: {
  readonly scrubEpoch: number;
  readonly align: OverlayAlign;
  readonly windowKey: GranularityWindowKey;
  readonly scale: OverlayScale;
  readonly refSeries: OverlaySeriesInput | null;
  readonly tgtSeries: OverlaySeriesInput | null;
  readonly refPt: AlignedPoint | null;
  readonly tgtPt: AlignedPoint | null;
  readonly onExpand: () => void;
}): ReactElement {
  return (
    <div className="readout-bar">
      <div className="readout-lines">
        <div className="readout-l1">{formatEpoch(scrubEpoch, true)} {align === "local" ? "local" : "UTC"} · {windowKey} · {scale === "p50" ? "÷ p50" : scale === "zscore" ? "Z-score" : "Raw kW"}</div>
        <div className="readout-l2">
          {refSeries && <span className="ro-ref">Ref ({refSeries.label}): {refPt?.y !== null && refPt ? formatOverlayVal(refPt.y, scale) : "—"}</span>}
          {tgtSeries && <span className="ro-tgt">Tgt ({tgtSeries.label}): {tgtPt?.y !== null && tgtPt ? formatOverlayVal(tgtPt.y, scale) : "—"}</span>}
        </div>
      </div>
      <button type="button" className="expand-btn" onClick={onExpand} aria-label="Expand overlay chart">⤢</button>
    </div>
  );
}

export function GranularityExplorerChart({
  grid,
  windowKey,
  refSeries,
  tgtSeries,
  scale,
  align,
  fullscreenOpen,
  onFullscreenChange,
  onScrubLockChange,
}: {
  readonly grid: GranularityTraceGrid;
  readonly windowKey: GranularityWindowKey;
  readonly refSeries: OverlaySeriesInput | null;
  readonly tgtSeries: OverlaySeriesInput | null;
  readonly scale: OverlayScale;
  readonly align: OverlayAlign;
  readonly fullscreenOpen: boolean;
  readonly onFullscreenChange: (open: boolean) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const model = buildOverlayChartModel(grid, windowKey, refSeries, tgtSeries, scale, align);
  const pointCount = Math.max(1, model.refPoints.length, model.tgtPoints.length);
  const [scrubIdx, setScrubIdx] = useState(pointCount - 1);
  const clamped = Math.max(0, Math.min(pointCount - 1, scrubIdx));
  const scrubEpoch = model.xMin + (pointCount <= 1 ? 0 : clamped / (pointCount - 1)) * Math.max(1, model.xMax - model.xMin);
  const readout = <OverlayReadoutBar scrubEpoch={scrubEpoch} align={align} windowKey={windowKey} scale={scale} refSeries={refSeries} tgtSeries={tgtSeries} refPt={nearestAligned(model.refPoints, scrubEpoch)} tgtPt={nearestAligned(model.tgtPoints, scrubEpoch)} onExpand={() => onFullscreenChange(true)} />;
  const surface = (
    <ScrubPlotSurface pointCount={pointCount} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={W} activeIndex={clamped} onScrubIndex={setScrubIdx} onScrubLockChange={onScrubLockChange} ariaLabel="Load overlay scrub">
      <OverlayPlotSvg model={model} scale={scale} scrubEpoch={scrubEpoch} />
    </ScrubPlotSurface>
  );
  return (
    <section className="chart-card">
      {readout}
      {surface}
      {(align === "local" || model.notes.length > 0) && <div className="scope-note">{align === "local" ? "Local wall-clock alignment shifts each source to local time of day. " : ""}{model.notes.join(" · ")}</div>}
      <FullscreenModal open={fullscreenOpen} title="Granularity Load Overlay" subtitle={`${windowKey} · ${scale} · ${align}`} onClose={() => onFullscreenChange(false)}>{readout}{surface}</FullscreenModal>
    </section>
  );
}
