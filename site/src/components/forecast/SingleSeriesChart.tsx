import type { ReactElement } from "react";
import { formatLocalAxisLabel, formatUtcIso } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { buildExceedanceRibbonPaths, collectBreachRugXs } from "./exceedanceVisuals";
import { formatPowerKw, formatPowerTick } from "./formatters";
import type { ForecastWindow, SingleSeriesModel, SingleSeriesPoint } from "./headroomModel";
import { buildSwitchMarkers, SwitchMarkerLines, type ChartSwitchMarker } from "./switchMarkers";

const SVG_W = 720;
const SVG_H = 228;
const PIN_H = 112;
const PAD_L = 54;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 26;

export interface SingleSeriesChartProps {
  readonly model: SingleSeriesModel;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly seriesLabel: string;
  readonly win: ForecastWindow;
  readonly showPersistence: boolean;
  readonly showOutlook: boolean;
  readonly scrubIndex: number;
  readonly timeZone?: string;
  readonly onScrubIndex: (idx: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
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

function SingleReadout({ point, seriesLabel }: { readonly point: SingleSeriesPoint; readonly seriesLabel: string }): ReactElement {
  const diff = point.actualKw !== null && point.forecastKw !== null ? point.actualKw - point.forecastKw : null;
  const isBreach = point.isBreach || (diff !== null && diff > 0);
  return (
    <div className="readout-bar" data-single-readout="1">
      <div className="readout-lines">
        <div className="readout-l1" title={`${seriesLabel} · Native Physical Load`}>{formatUtcIso(point.tsUtc)} · {seriesLabel}</div>
        <div className="readout-l2">
          <span className="ro-act">Actual {formatPowerKw(point.actualKw)}</span>
          <span className="ro-q">q99.9 {formatPowerKw(point.forecastKw)}</span>
          {point.persistenceKw !== null && <span className="fc-ro-muted">Pers {formatPowerKw(point.persistenceKw)}</span>}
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

function nativeScale(model: SingleSeriesModel, showPersistence: boolean, showOutlook: boolean) {
  const pts = model.points;
  const outlook = showOutlook ? model.outlookPoints : [];
  const startUtc = pts[0].tsUtc;
  const endUtc = outlook.length > 0 ? Math.max(pts[pts.length - 1].tsUtc, outlook[outlook.length - 1].tsUtc) : pts[pts.length - 1].tsUtc;
  const vals = [...pts.flatMap((p) => [p.actualKw, p.actualMinKw, p.forecastKw, showPersistence ? p.persistenceKw : null]), ...outlook.map((o) => o.forecastKw)].filter((v): v is number => v !== null && Number.isFinite(v));
  const yTicks = computeNiceTicks(Math.min(...vals), Math.max(...vals), 5);
  const minY = yTicks[0];
  const spanY = Math.max(1e-6, yTicks[yTicks.length - 1] - minY);
  const xOf = (ts: number): number => PAD_L + Math.max(0, Math.min(1, (ts - startUtc) / Math.max(1, endUtc - startUtc))) * (SVG_W - PAD_L - PAD_R);
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * (SVG_H - PAD_T - PAD_B);
  return { startUtc, endUtc, outlook, yTicks, xOf, yOf };
}

function NativeLoadAxes({ s, unit, scale, win, timeZone }: { readonly s: ReturnType<typeof nativeScale>; readonly unit: string; readonly scale: SingleSeriesModel["scale"]; readonly win: ForecastWindow; readonly timeZone?: string }): ReactElement {
  return (
    <>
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

function NativeLoadSvg({ model, s, markers, activeIdx, win, showPersistence, timeZone }: { readonly model: SingleSeriesModel; readonly s: ReturnType<typeof nativeScale>; readonly markers: readonly ChartSwitchMarker[]; readonly activeIdx: number; readonly win: ForecastWindow; readonly showPersistence: boolean; readonly timeZone?: string }): ReactElement {
  const pts = model.points;
  const active = pts[activeIdx];
  const ax = s.xOf(active.tsUtc);
  const plotBot = SVG_H - PAD_B;
  const bandPoly = buildRangeBand(pts, s.xOf, s.yOf);
  const ribbons = buildExceedanceRibbonPaths(pts.map((p) => ({ x: s.xOf(p.tsUtc), actual: p.actualKw, forecast: p.forecastKw })), s.yOf);
  const rugXs = collectBreachRugXs(pts.filter((p) => p.isBreach || (p.actualKw !== null && p.forecastKw !== null && p.actualKw > p.forecastKw)).map((p) => s.xOf(p.tsUtc)));
  const outlookPath = s.outlook.map((o, i) => `${i === 0 ? "M" : "L"}${s.xOf(o.tsUtc).toFixed(1)},${s.yOf(o.forecastKw).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label={`Native ${model.scale.unit} Actual vs q99.9 forecast`}>
      <NativeLoadAxes s={s} unit={model.scale.unit} scale={model.scale} win={win} timeZone={timeZone} />
      {bandPoly && <polygon points={bandPoly} fill="var(--accent-bg)" opacity="0.65" />}
      {showPersistence && <path d={buildLine(pts, (p) => p.persistenceKw, s.xOf, s.yOf)} fill="none" stroke="var(--baseline)" strokeWidth="1.5" strokeDasharray="4 3" />}
      {ribbons.map((d, idx) => <path key={idx} d={d} fill="var(--err)" fillOpacity="0.22" data-breach-ribbon="1" />)}
      <path d={buildLine(pts, (p) => p.actualKw, s.xOf, s.yOf)} fill="none" stroke="var(--actual-stroke)" strokeWidth="1.8" />
      <path d={buildLine(pts, (p) => p.forecastKw, s.xOf, s.yOf)} fill="none" stroke="var(--accent)" strokeWidth="2.1" strokeDasharray="6 3" />
      {outlookPath && <path d={outlookPath} fill="none" stroke="var(--ok)" strokeWidth="1.9" strokeDasharray="2 3" />}
      {rugXs.length > 0 && <g data-breach-rug="1">{rugXs.map((rx, idx) => <line key={idx} x1={rx} y1={plotBot + 1} x2={rx} y2={plotBot + 5} stroke="var(--err)" strokeWidth="1.5" />)}</g>}
      <SwitchMarkerLines markers={markers} topY={PAD_T} bottomY={plotBot} rightX={SVG_W - PAD_R} showLabels />
      <line x1={ax} y1={PAD_T} x2={ax} y2={plotBot} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      {active.actualKw !== null && <circle cx={ax} cy={s.yOf(active.actualKw)} r="4" fill="var(--actual-stroke)" stroke="var(--panel)" strokeWidth="1.5" />}
      {active.forecastKw !== null && <circle cx={ax} cy={s.yOf(active.forecastKw)} r="4" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.5" />}
    </svg>
  );
}

function PinballBarsSvg({ points, markers, activeIdx }: { readonly points: readonly SingleSeriesPoint[]; readonly markers: readonly ChartSwitchMarker[]; readonly activeIdx: number }): ReactElement {
  const maxPin = Math.max(0.01, ...points.map((p) => p.pinballKw ?? 0));
  const plotW = SVG_W - PAD_L - PAD_R;
  const plotH = PIN_H - 30;
  const baseY = 12 + plotH;
  const xOf = (i: number): number => PAD_L + (i / Math.max(1, points.length - 1)) * plotW;
  const yOf = (v: number): number => 12 + (1 - Math.max(0, Math.min(1, v / maxPin))) * plotH;
  const barW = Math.max(2, (plotW / Math.max(1, points.length)) * 0.72);
  return (
    <svg viewBox={`0 0 ${SVG_W} ${PIN_H}`} role="img" aria-label="Pinball loss breakdown">
      <line x1={PAD_L} y1={baseY} x2={SVG_W - PAD_R} y2={baseY} stroke="var(--border)" />
      <text x={PAD_L - 6} y={16} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">{formatPowerKw(maxPin)}</text>
      <text x={PAD_L - 6} y={baseY} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">0</text>
      {points.map((p, i) => {
        const cx = xOf(i) - barW / 2;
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
      <line x1={xOf(activeIdx)} y1={10} x2={xOf(activeIdx)} y2={baseY} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
    </svg>
  );
}

function PinballSubChart({ points, markers, activeIdx, onScrubIndex, onScrubLockChange }: { readonly points: readonly SingleSeriesPoint[]; readonly markers: readonly ChartSwitchMarker[]; readonly activeIdx: number; readonly onScrubIndex: (idx: number) => void; readonly onScrubLockChange?: (locked: boolean) => void }): ReactElement {
  const active = points[activeIdx];
  return (
    <div className="pinball-subchart" data-pinball-subchart="1">
      <div className="fc-pinball-head">
        <span>Synced Pinball Loss (τ=0.999)</span>
        <span className="mono">{formatUtcIso(active.tsUtc)} · <strong>{formatPowerKw(active.pinballKw)}</strong> (shortfall {formatPowerKw(active.shortfallKw)} · excess {formatPowerKw(active.excessKw)})</span>
      </div>
      <ScrubPlotSurface pointCount={points.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Synced pinball loss scrub surface">
        <PinballBarsSvg points={points} markers={markers} activeIdx={activeIdx} />
      </ScrubPlotSurface>
    </div>
  );
}

export function SingleSeriesChart({ model, timeline, horizonSeconds, seriesLabel, win, showPersistence, showOutlook, scrubIndex, timeZone, onScrubIndex, onScrubLockChange }: SingleSeriesChartProps): ReactElement {
  if (model.points.length === 0) return <div className="fc-status-note">Loading native load trace for {seriesLabel}…</div>;
  const activeIdx = Math.max(0, Math.min(model.points.length - 1, scrubIndex));
  const s = nativeScale(model, showPersistence, showOutlook);
  const plotW = SVG_W - PAD_L - PAD_R;
  const loadMarkers = buildSwitchMarkers(timeline, horizonSeconds, [s.startUtc, s.endUtc], PAD_L, plotW, timeZone);
  const pinballMarkers = buildSwitchMarkers(timeline, horizonSeconds, model.points.map((p) => p.tsUtc), PAD_L, plotW, timeZone);
  return (
    <div data-chart-mode="single">
      <SingleReadout point={model.points[activeIdx]} seriesLabel={seriesLabel} />
      <ScrubPlotSurface pointCount={model.points.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel={`${seriesLabel} native load scrub surface`}>
        <NativeLoadSvg model={model} s={s} markers={loadMarkers} activeIdx={activeIdx} win={win} showPersistence={showPersistence} timeZone={timeZone} />
      </ScrubPlotSurface>
      <div className="fc-chart-legend">
        <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--actual" />Actual</span>
        <span className="fc-legend-item"><span className="fc-legend-line" />q99.9 Forecast</span>
        {showPersistence && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--median" />Persistence</span>}
        {showOutlook && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--outlook" />Outlook</span>}
        <span className="fc-legend-item"><span className="fc-legend-band--breach" />Exceedance (Actual &gt; q99.9)</span>
        {loadMarkers.length > 0 && <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--switch" />Model switch</span>}
      </div>
      <PinballSubChart points={model.points} markers={pinballMarkers} activeIdx={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} />
    </div>
  );
}
