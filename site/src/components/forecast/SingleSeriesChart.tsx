import type { ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { buildExceedanceRibbonPaths, collectBreachRugXs } from "./exceedanceVisuals";
import { formatPowerKw, formatPowerTick } from "./formatters";
import type { ForecastWindow, SingleOutlookPoint, SingleSeriesModel, SingleSeriesPoint } from "./headroomModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";

const SVG_W = 720;
const SVG_H = 228;
const PIN_H = 112;
const PAD_L = 54;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 26;
const OUTLOOK_SCRUB_STEPS = 240;

export interface SingleSeriesChartProps {
  readonly model: SingleSeriesModel;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly seriesLabel: string;
  readonly win: ForecastWindow;
  readonly showOutlook: boolean;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

interface ResolvedScrub {
  readonly tsUtc: number;
  readonly history: SingleSeriesPoint | null;
  readonly outlook: SingleOutlookPoint | null;
}

function buildLine(points: readonly SingleSeriesPoint[], pick: (p: SingleSeriesPoint) => number | null, xOf: (ts: number) => number, yOf: (v: number) => number): string {
  const segs: string[] = [];
  let open = false;
  for (const p of points) {
    const val = pick(p);
    if (val === null) { open = false; continue; }
    segs.push(`${open ? "L" : "M"}${xOf(p.tsUtc).toFixed(1)},${yOf(val).toFixed(1)}`);
    open = true;
  }
  return segs.join(" ");
}

function buildRangeBand(points: readonly SingleSeriesPoint[], xOf: (ts: number) => number, yOf: (v: number) => number): string {
  const valid = points.filter((p) => p.actualKw !== null && p.actualMinKw !== null);
  if (valid.length < 2) return "";
  const hi = valid.map((p) => `${xOf(p.tsUtc).toFixed(1)},${yOf(p.actualKw!).toFixed(1)}`);
  const lo = [...valid].reverse().map((p) => `${xOf(p.tsUtc).toFixed(1)},${yOf(p.actualMinKw!).toFixed(1)}`);
  return [...hi, ...lo].join(" ");
}

function buildOutlookBand(outlook: readonly SingleOutlookPoint[], xOf: (ts: number) => number, yOf: (v: number) => number): string {
  const valid = outlook.filter((o) => o.forecastMinKw !== null);
  if (valid.length < 2) return "";
  const hi = valid.map((o) => `${xOf(o.tsUtc).toFixed(1)},${yOf(o.forecastKw).toFixed(1)}`);
  const lo = [...valid].reverse().map((o) => `${xOf(o.tsUtc).toFixed(1)},${yOf(o.forecastMinKw!).toFixed(1)}`);
  return [...hi, ...lo].join(" ");
}

function findNearestPoint<T extends { readonly tsUtc: number }>(points: readonly T[], targetTs: number): T | null {
  if (points.length === 0) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].tsUtc < targetTs) lo = mid + 1;
    else hi = mid;
  }
  const cand = points[lo];
  const prev = lo > 0 ? points[lo - 1] : null;
  return prev && Math.abs(prev.tsUtc - targetTs) <= Math.abs(cand.tsUtc - targetTs) ? prev : cand;
}

function resolveScrub(model: SingleSeriesModel, startUtc: number, endUtc: number, outlook: readonly SingleOutlookPoint[], scrubIndex: number): ResolvedScrub {
  if (outlook.length === 0) {
    const idx = Math.max(0, Math.min(model.points.length - 1, scrubIndex));
    const pt = model.points[idx];
    return { tsUtc: pt.tsUtc, history: pt, outlook: null };
  }
  const clamped = Math.max(0, Math.min(OUTLOOK_SCRUB_STEPS - 1, scrubIndex));
  const targetTs = Math.round(startUtc + (clamped / (OUTLOOK_SCRUB_STEPS - 1)) * Math.max(1, endUtc - startUtc));
  if (targetTs > model.asOfUtc) {
    const o = findNearestPoint(outlook, targetTs);
    return { tsUtc: o?.tsUtc ?? targetTs, history: null, outlook: o };
  }
  const h = findNearestPoint(model.points, targetTs);
  return { tsUtc: h?.tsUtc ?? targetTs, history: h, outlook: null };
}

function OutlookReadoutBar({ outlook, seriesLabel }: { readonly outlook: SingleOutlookPoint; readonly seriesLabel: string }): ReactElement {
  const rangeText = outlook.forecastMinKw !== null ? `Range ${formatPowerKw(outlook.forecastMinKw)}–${formatPowerKw(outlook.forecastKw)}` : null;
  return (
    <div className="readout-bar" data-single-readout="1" data-outlook-active="1">
      <div className="readout-lines">
        <div className="readout-l1" title={`${seriesLabel} · Forward Outlook`}>{`${formatUtcIso(outlook.tsUtc)} · ${seriesLabel} · Forward Outlook`}</div>
        <div className="readout-l2">
          <span className="ro-margin">{`Projected q99.9 ${formatPowerKw(outlook.forecastKw)}`}</span>
          {rangeText && <span className="fc-ro-muted">{rangeText}</span>}
          {outlook.forecasterId && <span className="ro-q">{`Model ${outlook.forecasterId}`}</span>}
        </div>
      </div>
    </div>
  );
}

function SingleReadout({ scrub, seriesLabel }: { readonly scrub: ResolvedScrub; readonly seriesLabel: string }): ReactElement {
  if (scrub.outlook) return <OutlookReadoutBar outlook={scrub.outlook} seriesLabel={seriesLabel} />;
  const point = scrub.history!;
  const diff = point.actualKw !== null && point.forecastKw !== null ? point.actualKw - point.forecastKw : null;
  const isBreach = point.isBreach || (diff !== null && diff > 0);
  return (
    <div className="readout-bar" data-single-readout="1">
      <div className="readout-lines">
        <div className="readout-l1" title={`${seriesLabel} · Native Physical Load`}>{`${formatUtcIso(point.tsUtc)} · ${seriesLabel}`}</div>
        <div className="readout-l2">
          <span className="ro-act">Actual {formatPowerKw(point.actualKw)}</span>
          <span className="ro-q">q99.9 {formatPowerKw(point.forecastKw)}</span>
          {diff !== null && (
            <span className={isBreach ? "ro-breach" : "ro-margin"}>
              {isBreach ? `▲ Breach +${formatPowerKw(diff)}` : `Headroom ${formatPowerKw(-diff)}`}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

function nativeScale(model: SingleSeriesModel, showOutlook: boolean) {
  const pts = model.points;
  const outlook = showOutlook ? model.outlookPoints : [];
  const startUtc = pts[0].tsUtc;
  const endUtc = outlook.length > 0 ? Math.max(pts[pts.length - 1].tsUtc, outlook[outlook.length - 1].tsUtc) : pts[pts.length - 1].tsUtc;
  const vals = [
    ...pts.flatMap((p) => [p.actualKw, p.actualMinKw, p.forecastKw]),
    ...outlook.flatMap((o) => [o.forecastKw, o.forecastMinKw]),
  ].filter((v): v is number => v !== null && Number.isFinite(v));
  const yTicks = computeNiceTicks(Math.min(...vals), Math.max(...vals), 5);
  const minY = yTicks[0];
  const spanY = Math.max(1e-6, yTicks[yTicks.length - 1] - minY);
  const xOf = (ts: number): number => PAD_L + Math.max(0, Math.min(1, (ts - startUtc) / Math.max(1, endUtc - startUtc))) * (SVG_W - PAD_L - PAD_R);
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * (SVG_H - PAD_T - PAD_B);
  const nowX = outlook.length > 0 && model.asOfUtc > startUtc && model.asOfUtc < endUtc ? xOf(model.asOfUtc) : null;
  return { startUtc, endUtc, outlook, yTicks, xOf, yOf, nowX };
}

function NativeLoadAxes({ s, unit, scale, win, timeZone }: { readonly s: ReturnType<typeof nativeScale>; readonly unit: string; readonly scale: SingleSeriesModel["scale"]; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const plotBot = SVG_H - PAD_B;
  return (
    <>
      {s.nowX !== null && (
        <g data-forward-zone="1">
          <rect x={s.nowX} y={PAD_T} width={Math.max(0, SVG_W - PAD_R - s.nowX)} height={plotBot - PAD_T} fill="var(--accent-bg)" fillOpacity="0.65" />
          <line x1={s.nowX} y1={PAD_T} x2={s.nowX} y2={plotBot} stroke="var(--accent)" strokeWidth="1.2" strokeDasharray="3 3" />
          <text x={s.nowX + 4} y={PAD_T + 10} fill="var(--accent)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">Now →</text>
        </g>
      )}
      {s.yTicks.map((tv) => (
        <g key={tv}>
          <line x1={PAD_L} y1={s.yOf(tv)} x2={SVG_W - PAD_R} y2={s.yOf(tv)} stroke="var(--grid-line)" />
          <text x={PAD_L - 6} y={s.yOf(tv) + 3.5} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{formatPowerTick(tv, scale)}</text>
        </g>
      ))}
      <text x={PAD_L - 6} y={11} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">{unit}</text>
      {[0, 0.25, 0.5, 0.75, 1].map((f, i) => {
        const ts = Math.round(s.startUtc + (s.endUtc - s.startUtc) * f);
        return <text key={i} x={s.xOf(ts)} y={SVG_H - 7} textAnchor={i === 0 ? "start" : i === 4 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{formatLocalAxisLabel(ts, win, timeZone)}</text>;
      })}
    </>
  );
}

function NativeLoadSvg({ model, s, markers, scrub, win, timeZone }: { readonly model: SingleSeriesModel; readonly s: ReturnType<typeof nativeScale>; readonly markers: readonly ChartSwitchMarker[]; readonly scrub: ResolvedScrub; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  const pts = model.points;
  const ax = s.xOf(scrub.tsUtc);
  const plotBot = SVG_H - PAD_B;
  const bandPoly = buildRangeBand(pts, s.xOf, s.yOf);
  const outlookBand = buildOutlookBand(s.outlook, s.xOf, s.yOf);
  const ribbons = buildExceedanceRibbonPaths(pts.map((p) => ({ x: s.xOf(p.tsUtc), actual: p.actualKw, forecast: p.forecastKw })), s.yOf);
  const rugXs = collectBreachRugXs(pts.filter((p) => p.isBreach || (p.actualKw !== null && p.forecastKw !== null && p.actualKw > p.forecastKw)).map((p) => s.xOf(p.tsUtc)));
  const outlookPath = s.outlook.map((o, i) => `${i === 0 ? "M" : "L"}${s.xOf(o.tsUtc).toFixed(1)},${s.yOf(o.forecastKw).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label={`Native ${model.scale.unit} Actual vs q99.9 forecast`}>
      <NativeLoadAxes s={s} unit={model.scale.unit} scale={model.scale} win={win} timeZone={timeZone} />
      {bandPoly && <polygon points={bandPoly} fill="var(--accent-bg)" opacity="0.65" />}
      {outlookBand && <polygon points={outlookBand} fill="var(--ok)" fillOpacity="0.12" />}
      {ribbons.map((d, idx) => <path key={idx} d={d} fill="var(--err)" fillOpacity="0.22" data-breach-ribbon="1" />)}
      <path d={buildLine(pts, (p) => p.actualKw, s.xOf, s.yOf)} fill="none" stroke="var(--actual-stroke)" strokeWidth="1.8" />
      <path d={buildLine(pts, (p) => p.forecastKw, s.xOf, s.yOf)} fill="none" stroke="var(--accent)" strokeWidth="2.1" strokeDasharray="6 3" />
      {outlookPath && <path d={outlookPath} fill="none" stroke="var(--ok)" strokeWidth="2" strokeDasharray="2.5 2.5" data-forward-outlook="1" />}
      {rugXs.length > 0 && <g data-breach-rug="1">{rugXs.map((rx, idx) => <line key={idx} x1={rx} y1={plotBot + 1} x2={rx} y2={plotBot + 5} stroke="var(--err)" strokeWidth="1.5" />)}</g>}
      <SwitchMarkerLines markers={markers} topY={PAD_T} bottomY={plotBot} rightX={SVG_W - PAD_R} showLabels reservedTopIntervals={s.nowX !== null ? [[s.nowX, s.nowX + 46]] : undefined} />
      <line x1={ax} y1={PAD_T} x2={ax} y2={plotBot} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      {scrub.history?.actualKw !== null && scrub.history && <circle cx={ax} cy={s.yOf(scrub.history.actualKw)} r="4" fill="var(--actual-stroke)" stroke="var(--panel)" strokeWidth="1.5" />}
      {scrub.history?.forecastKw !== null && scrub.history && <circle cx={ax} cy={s.yOf(scrub.history.forecastKw)} r="4" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.5" />}
      {scrub.outlook && <circle cx={ax} cy={s.yOf(scrub.outlook.forecastKw)} r="4" fill="var(--ok)" stroke="var(--panel)" strokeWidth="1.5" />}
    </svg>
  );
}

function PinballBarsSvg({ points, s, markers, cursorTs }: { readonly points: readonly SingleSeriesPoint[]; readonly s: ReturnType<typeof nativeScale>; readonly markers: readonly ChartSwitchMarker[]; readonly cursorTs: number }): ReactElement {
  const maxPin = Math.max(0.01, ...points.map((p) => p.pinballKw ?? 0));
  const plotW = SVG_W - PAD_L - PAD_R;
  const plotH = PIN_H - 30;
  const baseY = 12 + plotH;
  const yOf = (v: number): number => 12 + (1 - Math.max(0, Math.min(1, v / maxPin))) * plotH;
  const histW = s.nowX !== null ? Math.max(20, s.nowX - PAD_L) : plotW;
  const barW = Math.max(1.8, (histW / Math.max(1, points.length)) * 0.72);
  return (
    <svg viewBox={`0 0 ${SVG_W} ${PIN_H}`} role="img" aria-label="Pinball loss breakdown">
      {s.nowX !== null && (
        <g data-pinball-forward-zone="1">
          <rect x={s.nowX} y={10} width={Math.max(0, SVG_W - PAD_R - s.nowX)} height={baseY - 10} fill="var(--accent-bg)" fillOpacity="0.65" />
          <line x1={s.nowX} y1={10} x2={s.nowX} y2={baseY} stroke="var(--accent)" strokeWidth="1.1" strokeDasharray="3 3" />
        </g>
      )}
      <line x1={PAD_L} y1={baseY} x2={SVG_W - PAD_R} y2={baseY} stroke="var(--border)" />
      <text x={PAD_L - 6} y={16} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">{formatPowerKw(maxPin)}</text>
      <text x={PAD_L - 6} y={baseY} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">0</text>
      {points.map((p) => {
        const cx = s.xOf(p.tsUtc) - barW / 2;
        const exTop = yOf(p.excessKw);
        const totTop = yOf(p.excessKw + p.shortfallKw);
        return (
          <g key={p.tsUtc}>
            {p.excessKw > 0 && <rect x={cx} y={exTop} width={barW} height={Math.max(1, baseY - exTop)} fill="var(--accent)" opacity="0.65" />}
            {p.shortfallKw > 0 && <rect x={cx} y={totTop} width={barW} height={Math.max(1, exTop - totTop)} fill="var(--err)" />}
          </g>
        );
      })}
      <SwitchMarkerLines markers={markers} topY={10} bottomY={baseY} rightX={SVG_W - PAD_R} showLabels={false} />
      <line x1={s.xOf(cursorTs)} y1={10} x2={s.xOf(cursorTs)} y2={baseY} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
    </svg>
  );
}

function PinballSubChart({ points, s, markers, scrub, stepCount, activeIdx, onScrubIndex, onScrubLockChange }: { readonly points: readonly SingleSeriesPoint[]; readonly s: ReturnType<typeof nativeScale>; readonly markers: readonly ChartSwitchMarker[]; readonly scrub: ResolvedScrub; readonly stepCount: number; readonly activeIdx: number; readonly onScrubIndex: (idx: number) => void; readonly onScrubLockChange?: (locked: boolean) => void }): ReactElement {
  const active = scrub.history;
  return (
    <div className="pinball-subchart" data-pinball-subchart="1">
      <div className="fc-pinball-head">
        <span>Synced Pinball Loss (τ=0.999)</span>
        <span className="mono">
          {active
            ? <>{formatUtcIso(active.tsUtc)} · <strong>{formatPowerKw(active.pinballKw)}</strong> (shortfall {formatPowerKw(active.shortfallKw)} · excess {formatPowerKw(active.excessKw)})</>
            : `${formatUtcIso(scrub.tsUtc)} · Awaiting actuals (forward outlook)`}
        </span>
      </div>
      <ScrubPlotSurface pointCount={stepCount} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Synced pinball loss scrub surface">
        <PinballBarsSvg points={points} s={s} markers={markers} cursorTs={scrub.tsUtc} />
      </ScrubPlotSurface>
    </div>
  );
}

export function SingleSeriesChart({ model, timeline, horizonSeconds, seriesLabel, win, showOutlook, scrubIndex, timeZone, onScrubIndex, onScrubLockChange }: SingleSeriesChartProps): ReactElement {
  if (model.points.length === 0) return <div className="fc-status-note">Loading native load trace for {seriesLabel}…</div>;
  const s = nativeScale(model, showOutlook);
  const stepCount = s.outlook.length > 0 ? OUTLOOK_SCRUB_STEPS : model.points.length;
  const activeIdx = Math.max(0, Math.min(stepCount - 1, scrubIndex));
  const scrub = resolveScrub(model, s.startUtc, s.endUtc, s.outlook, activeIdx);
  const plotW = SVG_W - PAD_L - PAD_R;
  const markers = buildSwitchMarkers(timeline, horizonSeconds, [s.startUtc, s.endUtc], PAD_L, plotW, timeZone);
  return (
    <div data-chart-mode="single">
      <SingleReadout scrub={scrub} seriesLabel={seriesLabel} />
      <ScrubPlotSurface pointCount={stepCount} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel={`${seriesLabel} native load scrub surface`}>
        <NativeLoadSvg model={model} s={s} markers={markers} scrub={scrub} win={win} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--actual" />Actual</span>
        <span className="fc-legend-item"><span className="fc-legend-line" />q99.9 Forecast</span>
        {s.outlook.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--outlook" />Forward Outlook</span>}
        <span className="fc-legend-item"><span className="fc-legend-band--breach" />Exceedance (Actual &gt; q99.9)</span>
        {markers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
      <PinballSubChart points={model.points} s={s} markers={markers} scrub={scrub} stepCount={stepCount} activeIdx={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} />
    </div>
  );
}
