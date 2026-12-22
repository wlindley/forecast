import type { ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { formatPowerKw } from "./formatters";
import type { HorizonSlug } from "./forecastState";
import type { ForecastWindow } from "./headroomModel";
import { findNearestPoint, type ForwardOutlookModel, type OutlookSeriesCurve, type OutlookSeriesPoint } from "./outlookModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";

const SVG_W = 720;
const SVG_H = 236;
const PAD_L = 54;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 26;
const SCRUB_STEPS = 240;

export interface ForwardOutlookChartProps {
  readonly model: ForwardOutlookModel;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizon: HorizonSlug;
  readonly horizonSeconds: number;
  readonly win: ForecastWindow;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
  readonly onJumpToSingle: (seriesId: string) => void;
}

interface OutlookScale {
  readonly yTicks: readonly number[];
  readonly xOf: (ts: number) => number;
  readonly yOf: (pct: number) => number;
  readonly nowX: number | null;
}

function buildScale(model: ForwardOutlookModel): OutlookScale {
  const yTicks = computeNiceTicks(Math.min(0, model.minPct), Math.max(120, model.maxPct), 5);
  const minY = yTicks[0];
  const spanY = Math.max(1e-3, yTicks[yTicks.length - 1] - minY);
  const plotW = SVG_W - PAD_L - PAD_R;
  const plotH = SVG_H - PAD_T - PAD_B;
  const spanT = Math.max(1, model.endUtc - model.startUtc);
  const xOf = (ts: number): number => PAD_L + Math.max(0, Math.min(1, (ts - model.startUtc) / spanT)) * plotW;
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * plotH;
  const nowX = model.hasForward && model.asOfUtc > model.startUtc && model.asOfUtc < model.endUtc ? xOf(model.asOfUtc) : null;
  return { yTicks, xOf, yOf, nowX };
}

function buildPath(pts: readonly OutlookSeriesPoint[], xOf: (ts: number) => number, yOf: (v: number) => number): string {
  return pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.tsUtc).toFixed(1)},${yOf(p.pctOfMean).toFixed(1)}`).join(" ");
}

function buildForwardBand(curve: OutlookSeriesCurve, xOf: (ts: number) => number, yOf: (v: number) => number): string {
  const valid = curve.forwardPoints.filter((p) => p.minKw !== null);
  if (valid.length < 2) return "";
  const hi = valid.map((p) => `${xOf(p.tsUtc).toFixed(1)},${yOf(p.pctOfMean).toFixed(1)}`);
  const lo = [...valid].reverse().map((p) => `${xOf(p.tsUtc).toFixed(1)},${yOf((p.minKw! / curve.scaleKw) * 100).toFixed(1)}`);
  return [...hi, ...lo].join(" ");
}

function resolveReadoutItems(model: ForwardOutlookModel, targetTs: number) {
  const isFuture = targetTs > model.asOfUtc;
  const maxGap = Math.max(7200, (model.endUtc - model.startUtc) * 0.08);
  return {
    isFuture,
    items: model.curves.map((c) => {
      const fwd = isFuture ? findNearestPoint(c.forwardPoints, targetTs, maxGap) : null;
      const histAct = !isFuture ? findNearestPoint(c.actualPoints, targetTs, maxGap) : null;
      const histFcst = !isFuture ? findNearestPoint(c.forecastPoints, targetTs, maxGap) : null;
      return { curve: c, point: fwd ?? histFcst ?? histAct, actual: histAct, forecast: fwd ?? histFcst };
    }),
  };
}

function OutlookReadout({ model, horizon, targetTs }: { readonly model: ForwardOutlookModel; readonly horizon: HorizonSlug; readonly targetTs: number }): ReactElement {
  const { isFuture, items } = resolveReadoutItems(model, targetTs);
  const modelId = isFuture ? (items.find((i) => i.point?.forecasterId)?.point?.forecasterId ?? null) : null;
  const tag = isFuture ? `Projected +${horizon} Outlook${modelId ? ` · ${modelId}` : ""}` : "Historical Context (% of 30d mean |Actual|)";
  return (
    <div className="readout-bar" data-outlook-readout="1">
      <div className="readout-lines">
        <div className="readout-l1">{`${formatUtcIso(targetTs)} · ${tag}`}</div>
        <div className="readout-l2">
          {items.map(({ curve, forecast, actual }) => {
            const shown = isFuture ? forecast : (actual ?? forecast);
            return (
              <span key={curve.seriesId} className="fc-ro-item">
                <span className="chip-dot" style={{ background: curve.color }} />
                <span>{curve.shortLabel}</span>
                <strong>{shown ? formatPowerKw(shown.valueKw) : "—"}</strong>
                {shown && <span className="fc-ro-muted">({`${Math.round(shown.pctOfMean)}%`})</span>}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function OutlookAxes({ model, scale, win, timeZone }: { readonly model: ForwardOutlookModel; readonly scale: OutlookScale; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const plotBot = SVG_H - PAD_B;
  return (
    <>
      {scale.nowX !== null && (
        <g data-forward-zone="1">
          <rect x={scale.nowX} y={PAD_T} width={Math.max(0, SVG_W - PAD_R - scale.nowX)} height={plotBot - PAD_T} fill="var(--accent-bg)" fillOpacity="0.65" />
          <line x1={scale.nowX} y1={PAD_T} x2={scale.nowX} y2={plotBot} stroke="var(--accent)" strokeWidth="1.2" strokeDasharray="3 3" />
          <text x={scale.nowX + 4} y={PAD_T + 10} fill="var(--accent)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">Now →</text>
        </g>
      )}
      {scale.yTicks.map((tv) => (
        <g key={tv}>
          <line x1={PAD_L} y1={scale.yOf(tv)} x2={SVG_W - PAD_R} y2={scale.yOf(tv)} stroke="var(--grid-line)" strokeDasharray={tv === 100 ? "4 3" : undefined} />
          <text x={PAD_L - 6} y={scale.yOf(tv) + 3.5} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{`${Math.round(tv)}%`}</text>
        </g>
      ))}
      <text x={PAD_L - 6} y={11} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">% mean</text>
      {[0, 0.25, 0.5, 0.75, 1].map((f, i) => {
        const ts = Math.round(model.startUtc + (model.endUtc - model.startUtc) * f);
        return <text key={i} x={scale.xOf(ts)} y={SVG_H - 7} textAnchor={i === 0 ? "start" : i === 4 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{formatLocalAxisLabel(ts, win, timeZone)}</text>;
      })}
    </>
  );
}

function OutlookSvg({ model, scale, markers, targetTs, win, timeZone }: { readonly model: ForwardOutlookModel; readonly scale: OutlookScale; readonly markers: readonly ChartSwitchMarker[]; readonly targetTs: number; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const plotBot = SVG_H - PAD_B;
  const cx = scale.xOf(targetTs);
  const { items } = resolveReadoutItems(model, targetTs);
  const showBand = model.curves.length === 1;
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="Projected forward forecast normalized to 30d mean load">
      <OutlookAxes model={model} scale={scale} win={win} timeZone={timeZone} />
      {model.curves.map((c) => {
        const band = showBand ? buildForwardBand(c, scale.xOf, scale.yOf) : "";
        return (
          <g key={c.seriesId} data-outlook-series={c.seriesId}>
            {band && <polygon points={band} fill={c.color} fillOpacity="0.14" />}
            {c.actualPoints.length > 1 && <path d={buildPath(c.actualPoints, scale.xOf, scale.yOf)} fill="none" stroke={c.color} strokeWidth="1.4" strokeOpacity="0.48" />}
            {c.forecastPoints.length > 1 && <path d={buildPath(c.forecastPoints, scale.xOf, scale.yOf)} fill="none" stroke={c.color} strokeWidth="1.3" strokeDasharray="5 3" strokeOpacity="0.45" />}
            {c.forwardPoints.length > 1 && <path d={buildPath(c.forwardPoints, scale.xOf, scale.yOf)} fill="none" stroke={c.color} strokeWidth="2.2" strokeDasharray="2.5 2.5" data-forward-outlook="1" />}
          </g>
        );
      })}
      <SwitchMarkerLines markers={markers} topY={PAD_T} bottomY={plotBot} rightX={SVG_W - PAD_R} showLabels reservedTopIntervals={scale.nowX !== null ? [[scale.nowX, scale.nowX + 46]] : undefined} />
      <line x1={cx} y1={PAD_T} x2={cx} y2={plotBot} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      {items.map(({ curve, point }) => point ? <circle key={`d-${curve.seriesId}`} cx={scale.xOf(point.tsUtc)} cy={scale.yOf(point.pctOfMean)} r="4" fill={curve.color} stroke="var(--panel)" strokeWidth="1.5" /> : null)}
    </svg>
  );
}

function OutlookPeakStrip({ curves, horizon, timeZone, onJumpToSingle }: { readonly curves: readonly OutlookSeriesCurve[]; readonly horizon: HorizonSlug; readonly timeZone?: string; readonly onJumpToSingle: (id: string) => void }): ReactElement {
  return (
    <div className="contrib-strip" data-outlook-summary="1">
      {curves.map((c) => (
        <div key={c.seriesId} className="contrib-pill">
          <div className="fc-contrib-left">
            <div className="fc-contrib-name"><span className="chip-dot" style={{ background: c.color }} /><span className="fc-trunc" title={c.label}>{c.shortLabel}</span></div>
            <div className="fc-contrib-meta">
              {`+${horizon} Peak ${formatPowerKw(c.maxForecastKw)}`}
              {c.maxForecastUtc ? ` (${formatLocalAxisLabel(c.maxForecastUtc, "30d", timeZone)})` : ""}
              {c.meanForecastKw !== null ? ` · Mean ${formatPowerKw(c.meanForecastKw)}` : ""}
            </div>
          </div>
          <button type="button" className="contrib-jump" onClick={() => onJumpToSingle(c.seriesId)}>Single →</button>
        </div>
      ))}
    </div>
  );
}

export function ForwardOutlookChart({ model, timeline, horizon, horizonSeconds, win, scrubIndex, timeZone, onScrubIndex, onScrubLockChange, onJumpToSingle }: ForwardOutlookChartProps): ReactElement {
  if (model.curves.length === 0) {
    return <div className="fc-status-note" data-chart-mode="outlook">Loading forward projection traces…</div>;
  }
  const activeIdx = Math.max(0, Math.min(SCRUB_STEPS - 1, scrubIndex));
  const targetTs = Math.round(model.startUtc + (activeIdx / (SCRUB_STEPS - 1)) * Math.max(1, model.endUtc - model.startUtc));
  const scale = buildScale(model);
  const markers = buildSwitchMarkers(timeline, horizonSeconds, [model.startUtc, model.endUtc], PAD_L, SVG_W - PAD_L - PAD_R, timeZone);
  return (
    <div data-chart-mode="outlook">
      <OutlookReadout model={model} horizon={horizon} targetTs={targetTs} />
      <ScrubPlotSurface pointCount={SCRUB_STEPS} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel={`Projected +${horizon} forward forecast scrub surface`}>
        <OutlookSvg model={model} scale={scale} markers={markers} targetTs={targetTs} win={win} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--actual" />Historical Actual (faint)</span>
        <span className="fc-legend-item"><span className="fc-legend-line" />Historical q99.9</span>
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--outlook" />{`Projected +${horizon} q99.9`}</span>
        {markers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
      <OutlookPeakStrip curves={model.curves} horizon={horizon} timeZone={timeZone} onJumpToSingle={onJumpToSingle} />
    </div>
  );
}
