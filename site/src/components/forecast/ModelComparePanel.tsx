import { useState, type ReactElement } from "react";
import { formatLocalShortDate, formatLocalTime, formatUtcIso } from "../../data/timeFormat";
import type { ModelsTrace } from "../../data/types";
import { FullscreenModal } from "../FullscreenModal";
import { shortSeriesLabel } from "../modelsLeaderboard";
import { computeNiceTicks } from "../modelsTraceModel";
import { ScrubPlotSurface } from "../ScrubPlotSurface";
import { buildModelCompareData, type ComparePoint, type ModelCompareData } from "./compareModel";
import { collectBreachRugXs } from "./exceedanceVisuals";
import { formatBreachRatio, formatCovPct, formatDurationSec, formatHorizonTitle, formatPowerKw, formatPowerTick, formatWqlPct } from "./formatters";
import type { HorizonSlug } from "./forecastState";
import type { ForecastModelRow } from "./leaderboardModel";

const SVG_W = 720;
const SVG_H = 240;
const PIN_H = 112;
const PAD_L = 54;
const PAD_R = 14;
const PAD_T = 18;
const PAD_B = 38;

export interface ModelComparePanelProps {
  readonly horizon: HorizonSlug;
  readonly rows: readonly ForecastModelRow[];
  readonly modelA: string | null;
  readonly modelB: string | null;
  readonly seriesIds: readonly string[];
  readonly activeSeriesId: string | null;
  readonly traceA: ModelsTrace | null;
  readonly traceB: ModelsTrace | null;
  readonly targetQuantile: number;
  readonly loadingTraces: boolean;
  readonly timeZone?: string;
  readonly onChangeModelA: (alias: string) => void;
  readonly onChangeModelB: (alias: string) => void;
  readonly onChangeSeries: (seriesId: string) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

function CompareDeltaScorecard({ rowA, rowB }: { readonly rowA: ForecastModelRow | null; readonly rowB: ForecastModelRow | null }): ReactElement {
  const wqlDelta = rowA?.normalizedPinballPct != null && rowB?.normalizedPinballPct != null ? rowA.normalizedPinballPct - rowB.normalizedPinballPct : null;
  const breachDelta = rowA && rowB ? rowA.exceedanceCount - rowB.exceedanceCount : null;
  return (
    <div className="compare-scorecard" data-compare-scorecard="1">
      <div className="bkpi"><div className="bkpi-k">wQL % (A vs B)</div><div className="bkpi-v"><span className="fc-val-accent">{formatWqlPct(rowA?.normalizedPinballPct)}</span> / <span className="fc-val-model-b">{formatWqlPct(rowB?.normalizedPinballPct)}</span></div><div className={`bkpi-s${wqlDelta !== null && wqlDelta <= 0 ? " ok" : " warn"}`}>{wqlDelta !== null ? `Δ ${wqlDelta > 0 ? "+" : ""}${wqlDelta.toFixed(3)}% (A−B)` : "—"}</div></div>
      <div className="bkpi"><div className="bkpi-k">Model A Coverage</div><div className="bkpi-v fc-val-accent">{formatCovPct(rowA?.coveragePct)}</div><div className="bkpi-s">{formatBreachRatio(rowA?.exceedanceCount, rowA?.evaluatedSlots, undefined, true)}</div></div>
      <div className="bkpi"><div className="bkpi-k">Model B Coverage</div><div className="bkpi-v fc-val-model-b">{formatCovPct(rowB?.coveragePct)}</div><div className="bkpi-s">{formatBreachRatio(rowB?.exceedanceCount, rowB?.evaluatedSlots, undefined, true)}{breachDelta !== null ? ` · Δ ${breachDelta > 0 ? "+" : ""}${breachDelta}` : ""}</div></div>
      <div className="bkpi"><div className="bkpi-k">Abstain · Eval Time</div><div className="bkpi-v">{rowA?.abstentionRatePct != null ? `${rowA.abstentionRatePct.toFixed(2)}%` : "—"} / {rowB?.abstentionRatePct != null ? `${rowB.abstentionRatePct.toFixed(2)}%` : "—"}</div><div className="bkpi-s">{formatDurationSec(rowA?.runtimeSeconds)} vs {formatDurationSec(rowB?.runtimeSeconds)}</div></div>
    </div>
  );
}

function CompareControls({ rows, modelA, modelB, seriesIds, activeSeriesId, onChangeModelA, onChangeModelB, onChangeSeries, onExpand }: Pick<ModelComparePanelProps, "rows" | "modelA" | "modelB" | "seriesIds" | "activeSeriesId" | "onChangeModelA" | "onChangeModelB" | "onChangeSeries"> & { readonly onExpand: () => void }): ReactElement {
  return (
    <div className="compare-controls">
      <div className="fc-row-grow">
        <span className="compare-slot-badge slot-a">A</span>
        <select className="select-clean fc-select-grow" aria-label="Compare Model A" value={modelA ?? ""} onChange={(e) => onChangeModelA(e.target.value)}>
          {rows.map((r) => <option key={r.modelAlias} value={r.modelAlias}>{r.modelAlias}</option>)}
        </select>
        <span className="fc-vs-label">vs</span>
        <span className="compare-slot-badge slot-b">B</span>
        <select className="select-clean fc-select-grow" aria-label="Compare Model B" value={modelB ?? ""} onChange={(e) => onChangeModelB(e.target.value)}>
          {rows.map((r) => <option key={r.modelAlias} value={r.modelAlias}>{r.modelAlias}</option>)}
        </select>
        <select className="select-clean fc-select-series" aria-label="Comparison series" value={activeSeriesId ?? ""} onChange={(e) => onChangeSeries(e.target.value)}>
          {seriesIds.map((id) => <option key={id} value={id}>{shortSeriesLabel(id)}</option>)}
        </select>
      </div>
      <button type="button" className="expand-btn" onClick={onExpand} aria-label="Expand 2-model comparison chart">⤢ Expand</button>
    </div>
  );
}

function CompareReadout({ point, seriesId, modelA, modelB }: { readonly point: ComparePoint; readonly seriesId: string; readonly modelA: string; readonly modelB: string }): ReactElement {
  const diffA = point.actualKw !== null && point.forecastAKw !== null ? point.actualKw - point.forecastAKw : null;
  const diffB = point.actualKw !== null && point.forecastBKw !== null ? point.actualKw - point.forecastBKw : null;
  return (
    <div className="readout-bar" data-compare-readout="1">
      <div className="readout-lines">
        <div className="readout-l1" title={`${modelA} vs ${modelB}`}>{formatUtcIso(point.tsUtc)} · {shortSeriesLabel(seriesId)} · {modelA} vs {modelB}</div>
        <div className="readout-l2">
          <span className="ro-act">Act {formatPowerKw(point.actualKw)}</span>
          <span className="ro-q">A {formatPowerKw(point.forecastAKw)}{diffA !== null && <span className={diffA > 0 ? "ro-breach" : "ro-margin"}>{diffA > 0 ? ` (▲ +${formatPowerKw(diffA)})` : ` (+${formatPowerKw(-diffA)})`}</span>}</span>
          <span className="ro-b">B {formatPowerKw(point.forecastBKw)}{diffB !== null && <span className={diffB > 0 ? "ro-breach" : "ro-margin"}>{diffB > 0 ? ` (▲ +${formatPowerKw(diffB)})` : ` (+${formatPowerKw(-diffB)})`}</span>}</span>
        </div>
      </div>
    </div>
  );
}

function buildComparePath(points: readonly ComparePoint[], pick: (p: ComparePoint) => number | null, xOf: (i: number) => number, yOf: (v: number) => number): string {
  const segs: string[] = [];
  let open = false;
  for (let i = 0; i < points.length; i += 1) {
    const val = pick(points[i]);
    if (val === null) { open = false; continue; }
    segs.push(`${open ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(val).toFixed(1)}`);
    open = true;
  }
  return segs.join(" ");
}

function buildDisagreementPolys(points: readonly ComparePoint[], xOf: (i: number) => number, yOf: (v: number) => number): readonly string[] {
  const polys: string[] = [];
  let run: number[] = [];
  const flush = (): void => {
    if (run.length >= 2) {
      const top = run.map((i) => `${xOf(i).toFixed(1)},${yOf(points[i].forecastAKw!).toFixed(1)}`);
      const bot = [...run].reverse().map((i) => `${xOf(i).toFixed(1)},${yOf(points[i].forecastBKw!).toFixed(1)}`);
      polys.push([...top, ...bot].join(" "));
    }
    run = [];
  };
  for (let i = 0; i < points.length; i += 1) {
    if (points[i].forecastAKw !== null && points[i].forecastBKw !== null) run.push(i);
    else flush();
  }
  flush();
  return polys;
}

function CompareBreachRugTracks({ pts, xOf, plotBot }: { readonly pts: readonly ComparePoint[]; readonly xOf: (i: number) => number; readonly plotBot: number }): ReactElement {
  const rugA = collectBreachRugXs(pts.flatMap((p, i) => (p.breachA ? [xOf(i)] : [])));
  const rugB = collectBreachRugXs(pts.flatMap((p, i) => (p.breachB ? [xOf(i)] : [])));
  const trackAY = plotBot + 4;
  const trackBY = plotBot + 10;
  const plotW = SVG_W - PAD_L - PAD_R;
  return (
    <>
      <g data-breach-rug-a="1">
        <text x={PAD_L - 6} y={trackAY + 4} textAnchor="end" fill="var(--accent)" fontFamily="var(--font-mono)" fontSize="8.5" fontWeight="700">A</text>
        <rect x={PAD_L} y={trackAY} width={plotW} height={4} fill="var(--panel-alt)" />
        {rugA.map((rx, idx) => <line key={idx} x1={rx} y1={trackAY} x2={rx} y2={trackAY + 4} stroke="var(--err)" strokeWidth="1.5" />)}
      </g>
      <g data-breach-rug-b="1">
        <text x={PAD_L - 6} y={trackBY + 4} textAnchor="end" fill="var(--model-b)" fontFamily="var(--font-mono)" fontSize="8.5" fontWeight="700">B</text>
        <rect x={PAD_L} y={trackBY} width={plotW} height={4} fill="var(--panel-alt)" />
        {rugB.map((rx, idx) => <line key={idx} x1={rx} y1={trackBY} x2={rx} y2={trackBY + 4} stroke="var(--err)" strokeWidth="1.5" />)}
      </g>
    </>
  );
}

function CompareMainSvg({ data, activeIdx, timeZone }: { readonly data: ModelCompareData; readonly activeIdx: number; readonly timeZone?: string }): ReactElement {
  const pts = data.points;
  const vals = pts.flatMap((p) => [p.actualKw, p.forecastAKw, p.forecastBKw]).filter((v): v is number => v !== null);
  const yTicks = computeNiceTicks(Math.min(...vals), Math.max(...vals), 5);
  const minY = yTicks[0];
  const spanY = Math.max(1e-6, yTicks[yTicks.length - 1] - minY);
  const plotBot = SVG_H - PAD_B;
  const xOf = (i: number): number => PAD_L + (i / Math.max(1, pts.length - 1)) * (SVG_W - PAD_L - PAD_R);
  const yOf = (v: number): number => PAD_T + (1 - Math.max(0, Math.min(1, (v - minY) / spanY))) * (plotBot - PAD_T);
  const ax = xOf(activeIdx);
  const active = pts[activeIdx];
  const xIndices = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (pts.length - 1)));
  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="2-Model comparison chart Actual plus Model A and Model B">
      {yTicks.map((tv) => <g key={tv}><line x1={PAD_L} y1={yOf(tv)} x2={SVG_W - PAD_R} y2={yOf(tv)} stroke="var(--grid-line)" /><text x={PAD_L - 6} y={yOf(tv) + 3.5} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{formatPowerTick(tv, data.scale)}</text></g>)}
      <text x={PAD_L - 6} y={11} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="700">{data.scale.unit}</text>
      {buildDisagreementPolys(pts, xOf, yOf).map((poly, idx) => <polygon key={idx} points={poly} fill="var(--model-b-bg)" opacity="0.65" />)}
      <path d={buildComparePath(pts, (p) => p.actualKw, xOf, yOf)} fill="none" stroke="var(--actual-stroke)" strokeWidth="1.9" />
      <path d={buildComparePath(pts, (p) => p.forecastAKw, xOf, yOf)} fill="none" stroke="var(--accent)" strokeWidth="2.1" />
      <path d={buildComparePath(pts, (p) => p.forecastBKw, xOf, yOf)} fill="none" stroke="var(--model-b)" strokeWidth="2" strokeDasharray="6 3" />
      <CompareBreachRugTracks pts={pts} xOf={xOf} plotBot={plotBot} />
      <line x1={ax} y1={PAD_T} x2={ax} y2={plotBot + 14} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
      {active.actualKw !== null && <circle cx={ax} cy={yOf(active.actualKw)} r="3.8" fill="var(--actual-stroke)" stroke="var(--panel)" strokeWidth="1.4" />}
      {active.forecastAKw !== null && <circle cx={ax} cy={yOf(active.forecastAKw)} r="3.8" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.4" />}
      {active.forecastBKw !== null && <circle cx={ax} cy={yOf(active.forecastBKw)} r="3.8" fill="var(--model-b)" stroke="var(--panel)" strokeWidth="1.4" />}
      {xIndices.map((idx, pos) => <text key={`${pos}-${idx}`} x={xOf(idx)} y={SVG_H - 6} textAnchor={pos === 0 ? "start" : pos === xIndices.length - 1 ? "end" : "middle"} fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="10">{data.isDetail ? formatLocalTime(pts[idx].tsUtc, timeZone) : formatLocalShortDate(pts[idx].tsUtc, timeZone)}</text>)}
    </svg>
  );
}

function ComparePinballSvg({ pts, activeIdx }: { readonly pts: readonly ComparePoint[]; readonly activeIdx: number }): ReactElement {
  const maxVal = Math.max(0.01, ...pts.flatMap((p) => [p.pinballAKw ?? 0, p.pinballBKw ?? 0]));
  const plotW = SVG_W - PAD_L - PAD_R;
  const baseY = 12 + (PIN_H - 30);
  const xOf = (i: number): number => PAD_L + (i / Math.max(1, pts.length - 1)) * plotW;
  const yOf = (v: number): number => 12 + (1 - Math.max(0, Math.min(1, v / maxVal))) * (PIN_H - 30);
  const pairW = Math.max(2, (plotW / Math.max(1, pts.length)) * 0.4);
  return (
    <svg viewBox={`0 0 ${SVG_W} ${PIN_H}`} role="img" aria-label="Model A vs Model B pinball loss diff">
      <line x1={PAD_L} y1={baseY} x2={SVG_W - PAD_R} y2={baseY} stroke="var(--border)" />
      <text x={PAD_L - 6} y={16} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">{formatPowerKw(maxVal)}</text>
      <text x={PAD_L - 6} y={baseY} textAnchor="end" fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="9.5">0</text>
      {pts.map((p, i) => (
        <g key={p.tsUtc}>
          {p.pinballAKw !== null && p.pinballAKw > 0 && <rect x={xOf(i) - pairW} y={yOf(p.pinballAKw)} width={pairW} height={Math.max(1, baseY - yOf(p.pinballAKw))} fill="var(--accent)" opacity="0.82" />}
          {p.pinballBKw !== null && p.pinballBKw > 0 && <rect x={xOf(i)} y={yOf(p.pinballBKw)} width={pairW} height={Math.max(1, baseY - yOf(p.pinballBKw))} fill="var(--model-b)" opacity="0.82" />}
        </g>
      ))}
      <line x1={xOf(activeIdx)} y1={10} x2={xOf(activeIdx)} y2={baseY} stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 2.5" />
    </svg>
  );
}

function CompareLegend({ modelA, modelB }: { readonly modelA: string | null; readonly modelB: string | null }): ReactElement {
  return (
    <div className="fc-chart-legend">
      <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--actual" />Actual</span>
      <span className="fc-legend-item"><span className="fc-legend-line" />A: {modelA ?? "—"}</span>
      <span className="fc-legend-item"><span className="fc-legend-line fc-legend-line--model-b" />B: {modelB ?? "—"}</span>
      <span className="fc-legend-item"><span className="fc-legend-swatch fc-legend-swatch--model-b" />Disagreement band</span>
      <span className="fc-legend-item"><span className="fc-legend-rug" />A / B Breach rug</span>
    </div>
  );
}

function CompareGraphBody({ data, activeIdx, modelA, modelB, seriesId, loadingTraces, timeZone, onScrubIndex, onScrubLockChange }: { readonly data: ModelCompareData; readonly activeIdx: number; readonly modelA: string | null; readonly modelB: string | null; readonly seriesId: string | null; readonly loadingTraces: boolean; readonly timeZone?: string; readonly onScrubIndex: (i: number) => void; readonly onScrubLockChange?: (locked: boolean) => void }): ReactElement {
  if (data.points.length === 0) {
    return <div className="fc-status-note">{loadingTraces ? "Loading backtest trace shards for Model A and Model B…" : "No aligned backtest trace points available for this model pair and series."}</div>;
  }
  const active = data.points[activeIdx];
  return (
    <>
      <CompareReadout point={active} seriesId={seriesId ?? ""} modelA={modelA ?? "A"} modelB={modelB ?? "B"} />
      <ScrubPlotSurface pointCount={data.points.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="2-Model comparison scrub surface">
        <CompareMainSvg data={data} activeIdx={activeIdx} timeZone={timeZone} />
      </ScrubPlotSurface>
      <CompareLegend modelA={modelA} modelB={modelB} />
      <div className="pinball-subchart" data-compare-pinball="1">
        <div className="fc-pinball-head">
          <span>Synced Pinball Loss Diff (A vs B)</span>
          <span className="mono">{formatUtcIso(active.tsUtc)} · <strong className="fc-val-accent">A {formatPowerKw(active.pinballAKw)}</strong> vs <strong className="fc-val-model-b">B {formatPowerKw(active.pinballBKw)}</strong></span>
        </div>
        <ScrubPlotSurface pointCount={data.points.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={SVG_W} activeIndex={activeIdx} onScrubIndex={onScrubIndex} onScrubLockChange={onScrubLockChange} ariaLabel="Synced 2-model pinball loss diff scrub surface">
          <ComparePinballSvg pts={data.points} activeIdx={activeIdx} />
        </ScrubPlotSurface>
      </div>
    </>
  );
}

export function ModelComparePanel(props: ModelComparePanelProps): ReactElement {
  const [scrubIdx, setScrubIdx] = useState(Number.MAX_SAFE_INTEGER);
  const [expanded, setExpanded] = useState(false);
  const rowA = props.rows.find((r) => r.modelAlias === props.modelA) ?? null;
  const rowB = props.rows.find((r) => r.modelAlias === props.modelB) ?? null;
  const data = buildModelCompareData(props.traceA, props.traceB, props.targetQuantile);
  const activeIdx = Math.max(0, Math.min(data.points.length - 1, scrubIdx));
  const body = <CompareGraphBody data={data} activeIdx={activeIdx} modelA={props.modelA} modelB={props.modelB} seriesId={props.activeSeriesId} loadingTraces={props.loadingTraces} timeZone={props.timeZone} onScrubIndex={setScrubIdx} onScrubLockChange={props.onScrubLockChange} />;
  return (
    <section className="chart-card" aria-label="Head-to-Head 2-Model Comparison" data-model-compare="1">
      <div className="card-header">
        <span className="card-title">Head-to-Head Model Comparison · {formatHorizonTitle(props.horizon)}</span>
        <span className="card-meta">Actual + Model A + Model B (τ={props.targetQuantile})</span>
      </div>
      <CompareControls rows={props.rows} modelA={props.modelA} modelB={props.modelB} seriesIds={props.seriesIds} activeSeriesId={props.activeSeriesId} onChangeModelA={props.onChangeModelA} onChangeModelB={props.onChangeModelB} onChangeSeries={props.onChangeSeries} onExpand={() => setExpanded(true)} />
      <CompareDeltaScorecard rowA={rowA} rowB={rowB} />
      {body}
      <FullscreenModal open={expanded} title={`Compare: ${props.modelA ?? "A"} vs ${props.modelB ?? "B"}`} subtitle={`${props.activeSeriesId ? shortSeriesLabel(props.activeSeriesId) : ""} · ${formatHorizonTitle(props.horizon)}`} onClose={() => setExpanded(false)}>
        <div className="chart-card"><CompareDeltaScorecard rowA={rowA} rowB={rowB} />{body}</div>
      </FullscreenModal>
    </section>
  );
}
