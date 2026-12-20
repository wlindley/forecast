import { useState, type MouseEvent, type ReactElement } from "react";
import type { GranularityTraceGrid, GranularityWindowKey } from "../data/granularityTypes";
import {
  buildOverlayChartModel,
  buildSvgPath,
  type AlignedPoint,
  type OverlayAlign,
  type OverlayScale,
  type OverlaySeriesInput,
} from "./granularityChartModel";

const W = 880;
const H = 270;
const PAD_L = 58;
const PAD_R = 58;
const PAD_T = 22;
const PAD_B = 34;

export interface GranularityOverlayChartProps {
  readonly grid: GranularityTraceGrid;
  readonly windowKey: GranularityWindowKey;
  readonly refSeries: OverlaySeriesInput | null;
  readonly tgtSeries: OverlaySeriesInput | null;
  readonly scale: OverlayScale;
  readonly align: OverlayAlign;
}

function formatYVal(v: number, scale: OverlayScale): string {
  if (scale === "p50") return `${v.toFixed(1)}×`;
  if (scale === "zscore") return `${v >= 0 ? "+" : ""}${v.toFixed(1)}σ`;
  const a = Math.abs(v);
  if (a >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (a >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
  return a >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function formatAxisEpoch(epochSec: number, includeTime: boolean): string {
  const iso = new Date(epochSec * 1000).toISOString();
  return includeTime ? `${iso.slice(5, 10)} ${iso.slice(11, 16)}` : iso.slice(5, 10);
}

function nearestPoint(points: readonly AlignedPoint[], targetX: number): AlignedPoint | null {
  let best: AlignedPoint | null = null;
  let bestDist = Infinity;
  for (const pt of points) {
    if (pt.y === null) continue;
    const d = Math.abs(pt.xEpoch - targetX);
    if (d < bestDist) { bestDist = d; best = pt; }
  }
  return best;
}

function tickValues(lo: number, hi: number, count: number): readonly number[] {
  const out: number[] = [];
  for (let i = 0; i <= count; i += 1) out.push(lo + ((hi - lo) * i) / count);
  return out;
}

function OverlayAxes({
  xMin, xMax, yMin, yMax, y2Min, y2Max, scale, align, xAt, yAt, y2At,
}: {
  readonly xMin: number;
  readonly xMax: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly y2Min: number;
  readonly y2Max: number;
  readonly scale: OverlayScale;
  readonly align: OverlayAlign;
  readonly xAt: (x: number) => number;
  readonly yAt: (y: number) => number;
  readonly y2At: (y: number) => number;
}): ReactElement {
  const yTicks = tickValues(yMin, yMax, 4);
  const y2Ticks = scale === "raw" ? tickValues(y2Min, y2Max, 4) : [];
  const xTicks = tickValues(xMin, xMax, 5);
  const refLine = scale === "p50" && yMin < 1 && yMax > 1 ? 1 : scale === "zscore" && yMin < 0 && yMax > 0 ? 0 : null;
  return (
    <>
      {yTicks.map((v, i) => (
        <g key={`y-${i}`}>
          <line x1={PAD_L} y1={yAt(v)} x2={W - PAD_R} y2={yAt(v)} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={PAD_L - 6} y={yAt(v) + 3} textAnchor="end" fontSize="10" fill={scale === "raw" ? "var(--series-0)" : "var(--muted)"}>{formatYVal(v, scale)}</text>
        </g>
      ))}
      {y2Ticks.map((v, i) => (
        <text key={`y2-${i}`} x={W - PAD_R + 6} y={y2At(v) + 3} textAnchor="start" fontSize="10" fill="var(--series-1)">{formatYVal(v, "raw")}</text>
      ))}
      {refLine !== null && (
        <line x1={PAD_L} y1={yAt(refLine)} x2={W - PAD_R} y2={yAt(refLine)} stroke="var(--muted)" strokeWidth="1" strokeDasharray="4 3" />
      )}
      {xTicks.map((t, i) => (
        <text key={`x-${i}`} x={xAt(t)} y={H - 10} textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">
          {formatAxisEpoch(t, false)}
        </text>
      ))}
      <text x={PAD_L - 6} y={PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">{scale === "p50" ? "÷ p50" : scale === "zscore" ? "Z-score" : "Ref kW"}</text>
      {scale === "raw" && <text x={W - PAD_R + 6} y={PAD_T - 8} textAnchor="start" fontSize="9" fill="var(--series-1)">Target kW</text>}
      <text x={W / 2} y={H - 1} textAnchor="middle" fontSize="9" fill="var(--muted)">{align === "local" ? "Local wall-clock time" : "UTC"}</text>
    </>
  );
}

export function GranularityOverlayChart({
  grid, windowKey, refSeries, tgtSeries, scale, align,
}: GranularityOverlayChartProps): ReactElement {
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);
  const model = buildOverlayChartModel(grid, windowKey, refSeries, tgtSeries, scale, align);
  const xSpan = Math.max(1, model.xMax - model.xMin);
  const xAt = (x: number): number => PAD_L + ((x - model.xMin) / xSpan) * (W - PAD_L - PAD_R);
  const yAt = (y: number): number => H - PAD_B - ((y - model.yMin) / Math.max(1e-9, model.yMax - model.yMin)) * (H - PAD_T - PAD_B);
  const y2At = (y: number): number => H - PAD_B - ((y - model.y2Min) / Math.max(1e-9, model.y2Max - model.y2Min)) * (H - PAD_T - PAD_B);
  const refPath = buildSvgPath(model.refPoints, xAt, yAt);
  const tgtPath = buildSvgPath(model.tgtPoints, xAt, scale === "raw" ? y2At : yAt);
  const hoverRef = hoverEpoch === null ? null : nearestPoint(model.refPoints, hoverEpoch);
  const hoverTgt = hoverEpoch === null ? null : nearestPoint(model.tgtPoints, hoverEpoch);
  const onMove = (e: MouseEvent<SVGSVGElement>): void => {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (((e.clientX - rect.left) / Math.max(1, rect.width)) * W - PAD_L) / (W - PAD_L - PAD_R)));
    setHoverEpoch(model.xMin + frac * xSpan);
  };
  return (
    <div className="gran-chart-wrap">
      <div className="chart-legend meta">
        {refSeries && <span className="legend-item"><span className="series-dot" style={{ background: "var(--series-0)" }} />{refSeries.label}</span>}
        {tgtSeries && <span className="legend-item"><span className="series-dot" style={{ background: "var(--series-1)" }} />{tgtSeries.label}</span>}
        {hoverEpoch !== null && (
          <span className="mono gran-hover-readout">
            {formatAxisEpoch(hoverEpoch, true)} {align === "local" ? "local" : "UTC"}
            {hoverRef?.y !== null && hoverRef ? ` · Ref ${formatYVal(hoverRef.y, scale)}` : ""}
            {hoverTgt?.y !== null && hoverTgt ? ` · Tgt ${formatYVal(hoverTgt.y, scale)}` : ""}
          </span>
        )}
      </div>
      <div className="svg-scroll-wrap">
        <svg className="forecast-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Normalized load overlay chart" onMouseMove={onMove} onMouseLeave={() => setHoverEpoch(null)}>
          <OverlayAxes xMin={model.xMin} xMax={model.xMax} yMin={model.yMin} yMax={model.yMax} y2Min={model.y2Min} y2Max={model.y2Max} scale={scale} align={align} xAt={xAt} yAt={yAt} y2At={y2At} />
          {refPath && <path d={refPath} fill="none" stroke="var(--series-0)" strokeWidth="1.8" data-series="ref" />}
          {tgtPath && <path d={tgtPath} fill="none" stroke="var(--series-1)" strokeWidth="1.7" data-series="tgt" />}
          {hoverEpoch !== null && <line x1={xAt(hoverEpoch)} y1={PAD_T} x2={xAt(hoverEpoch)} y2={H - PAD_B} stroke="var(--text)" strokeWidth="0.9" strokeDasharray="3 2" />}
        </svg>
      </div>
      {align === "local" && <p className="meta">Local Time of Day shifts each source to its local wall clock so daily load shapes align (timestamps are not simultaneous UTC).</p>}
      {model.notes.length > 0 && <p className="meta">{model.notes.join(" · ")}</p>}
    </div>
  );
}
