import { useState, type ReactElement } from "react";
import type { ActiveModelPayload, ActiveModelSeriesPayload } from "../../data/types";
import { FullscreenModal } from "../FullscreenModal";
import { seriesColorForIndex } from "../modelsTraceModel";
import { BlendedEnvelopeChart } from "./BlendedEnvelopeChart";
import { coverageTone, formatBreachRatio, formatCovPct, formatHorizonTitle, formatMarginPct, formatPersistenceDelta, formatWqlPct } from "./formatters";
import type { ActiveForecastMode, HorizonSlug } from "./forecastState";
import {
  buildBlendedEnvelope,
  buildMultiSeriesTimeline,
  buildSeriesContributions,
  buildSingleSeriesModel,
  buildSuiteKpis,
  type ForecastWindow,
  type SuiteKpiSummary,
} from "./headroomModel";
import { ContributionStrip, MultiSeriesMarginChart } from "./MultiSeriesMarginChart";
import { SingleSeriesChart } from "./SingleSeriesChart";

export interface ActiveForecastPanelProps {
  readonly payload: ActiveModelPayload;
  readonly hydratedSeries: readonly ActiveModelSeriesPayload[];
  readonly horizon: HorizonSlug;
  readonly mode: ActiveForecastMode;
  readonly win: ForecastWindow;
  readonly selectedSeriesIds: readonly string[];
  readonly singleSeriesId: string;
  readonly persistenceWqlPct: number | null;
  readonly persistenceByTs: ReadonlyMap<number, number>;
  readonly loadingTraces: boolean;
  readonly timeZone?: string;
  readonly onModeChange: (mode: ActiveForecastMode) => void;
  readonly onWindowChange: (win: ForecastWindow) => void;
  readonly onToggleSeries: (seriesId: string) => void;
  readonly onSelectSingleSeries: (seriesId: string) => void;
  readonly onJumpToSingle: (seriesId: string) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

function SuiteKpiHeader({ kpis }: { readonly kpis: SuiteKpiSummary }): ReactElement {
  const wf = kpis.worstSeries;
  const wfTone = coverageTone(wf?.coveragePct);
  const tightTone = kpis.tightestMarginPct !== null && kpis.tightestMarginPct > 0 ? "err" : "ok";
  const deltaStr = formatPersistenceDelta(kpis.deltaVsPersistencePct);
  const deltaTone = kpis.deltaVsPersistencePct === null ? "" : (kpis.deltaVsPersistencePct <= 0 ? " ok" : " warn");
  return (
    <div className="blended-kpi-strip" data-suite-kpis="1">
      <div className="bkpi"><div className="bkpi-k">Suite GeoMean wQL</div><div className="bkpi-v">{formatWqlPct(kpis.geoMeanWqlPct)}</div><div className={`bkpi-s${deltaTone}`}>{deltaStr}</div></div>
      <div className="bkpi"><div className="bkpi-k">Pooled Coverage</div><div className="bkpi-v">{formatCovPct(kpis.pooledCoveragePct)}</div><div className="bkpi-s">{formatBreachRatio(kpis.totalBreaches, kpis.totalSlots, kpis.totalAbstainedSlots, true)}</div></div>
      <div className={`bkpi${wfTone === "err" ? " err" : wfTone === "warn" ? " warn" : ""}`}><div className="bkpi-k">Worst-Series Floor</div><div className="bkpi-v">{wf ? `${wf.shortLabel} ${formatCovPct(wf.coveragePct)}` : "—"}</div><div className={`bkpi-s${wfTone === "err" || wfTone === "warn" ? ` ${wfTone}` : ""}`}>{wf ? formatBreachRatio(wf.breaches, wf.slots, wf.abstainedSlots, true) : "—"}</div></div>
      <div className={`bkpi${tightTone === "err" ? " err" : ""}`}><div className="bkpi-k">Tightest Headroom</div><div className="bkpi-v">{formatMarginPct(kpis.tightestMarginPct)}</div><div className={`bkpi-s ${tightTone}`}>{kpis.tightestMarginPct !== null && kpis.tightestMarginPct > 0 ? "Peak breach" : "Max margin"}{kpis.tightestSeriesLabel ? ` (${kpis.tightestSeriesLabel})` : ""}</div></div>
    </div>
  );
}

function ActiveToolbar({
  horizon, mode, win, hasDetail24h, onModeChange, onWindowChange, onExpand,
}: {
  readonly horizon: HorizonSlug; readonly mode: ActiveForecastMode; readonly win: ForecastWindow;
  readonly hasDetail24h: boolean; readonly onModeChange: (m: ActiveForecastMode) => void;
  readonly onWindowChange: (w: ForecastWindow) => void; readonly onExpand: () => void;
}): ReactElement {
  return (
    <div className="card-header">
      <div className="fc-row-grow">
        <span className="card-title">Active Forecast · {formatHorizonTitle(horizon)}</span>
        <div className="seg-group" role="tablist" aria-label="Active forecast view mode">
          {(["blended", "multi", "single"] as const).map((m) => (
            <button key={m} type="button" role="tab" aria-selected={mode === m} className={`seg-btn${mode === m ? " active" : ""}`} onClick={() => onModeChange(m)}>
              {m === "blended" ? "Blended" : m === "multi" ? "Multi-Series" : "Single"}
            </button>
          ))}
        </div>
      </div>
      <div className="fc-row-flex">
        <div className="seg-group" role="group" aria-label="Scored window">
          <button type="button" className={`seg-btn${win === "24h" ? " active" : ""}`} disabled={!hasDetail24h} onClick={() => onWindowChange("24h")}>24h</button>
          <button type="button" className={`seg-btn${win === "30d" ? " active" : ""}`} onClick={() => onWindowChange("30d")}>30d</button>
        </div>
        <button type="button" className="expand-btn" onClick={onExpand} aria-label="Expand active forecast chart">⤢ Expand</button>
      </div>
    </div>
  );
}

function SingleSeriesPicker({
  allSeries, singleSeriesId, showPersistence, showOutlook, onSelectSingleSeries, onTogglePersistence, onToggleOutlook,
}: {
  readonly allSeries: readonly ActiveModelSeriesPayload[]; readonly singleSeriesId: string;
  readonly showPersistence: boolean; readonly showOutlook: boolean;
  readonly onSelectSingleSeries: (id: string) => void; readonly onTogglePersistence: () => void; readonly onToggleOutlook: () => void;
}): ReactElement {
  return (
    <div className="series-picker-bar">
      <span className="filter-label">Series</span>
      <select className="select-clean fc-select-series" aria-label="Single load series" value={singleSeriesId} onChange={(e) => onSelectSingleSeries(e.target.value)}>
        {allSeries.map((s) => <option key={s.seriesId} value={s.seriesId}>{s.label}</option>)}
      </select>
      <button type="button" className={`chip-toggle${showOutlook ? " active" : ""}`} aria-pressed={showOutlook} onClick={onToggleOutlook}>+Outlook</button>
      <button type="button" className={`chip-toggle${showPersistence ? " active" : ""}`} aria-pressed={showPersistence} onClick={onTogglePersistence}>+Persistence</button>
    </div>
  );
}

function MultiSeriesPicker({
  allSeries, selectedSeriesIds, onToggleSeries,
}: {
  readonly allSeries: readonly ActiveModelSeriesPayload[]; readonly selectedSeriesIds: readonly string[]; readonly onToggleSeries: (id: string) => void;
}): ReactElement {
  const atMin = selectedSeriesIds.length <= Math.min(2, allSeries.length);
  const atMax = selectedSeriesIds.length >= 5;
  return (
    <div className="series-picker-bar" role="group" aria-label="Series multi-select (2 to 5)">
      <span className="filter-label">Series ({selectedSeriesIds.length}/5)</span>
      {allSeries.map((s, idx) => {
        const active = selectedSeriesIds.includes(s.seriesId);
        return (
          <button key={s.seriesId} type="button" className={`chip-toggle${active ? " active" : ""}`} aria-pressed={active} disabled={(active && atMin) || (!active && atMax)} onClick={() => onToggleSeries(s.seriesId)}>
            <span className="chip-dot" style={{ background: seriesColorForIndex(idx) }} />
            <span>{s.shortLabel}</span>
          </button>
        );
      })}
    </div>
  );
}

function ActiveChartContent({
  props, scrubIdx, showPersistence, showOutlook, onScrubIdx,
}: {
  readonly props: ActiveForecastPanelProps; readonly scrubIdx: number;
  readonly showPersistence: boolean; readonly showOutlook: boolean; readonly onScrubIdx: (i: number) => void;
}): ReactElement {
  const allIds = props.hydratedSeries.map((s) => s.seriesId);
  const selected = props.hydratedSeries.filter((s) => props.selectedSeriesIds.includes(s.seriesId));
  const activeMulti = selected.length > 0 ? selected : props.hydratedSeries.slice(0, 3);
  const single = props.hydratedSeries.find((s) => s.seriesId === props.singleSeriesId) ?? props.hydratedSeries[0];
  if (props.mode === "blended") {
    return (
      <>
        <BlendedEnvelopeChart buckets={buildBlendedEnvelope(props.payload, activeMulti, props.win)} timeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} win={props.win} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} />
        <ContributionStrip contributions={buildSeriesContributions(activeMulti, allIds, props.win)} onJumpToSingle={props.onJumpToSingle} />
      </>
    );
  }
  if (props.mode === "multi") {
    return (
      <MultiSeriesMarginChart timeline={buildMultiSeriesTimeline(activeMulti, allIds, props.win, props.payload.asOfUtc)} forecasterTimeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} win={props.win} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} onJumpToSingle={props.onJumpToSingle} />
    );
  }
  return (
    <SingleSeriesChart model={buildSingleSeriesModel(single, props.win, props.payload.asOfUtc, props.payload.targetQuantile, showOutlook, props.persistenceByTs)} timeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} seriesLabel={single.label} win={props.win} showPersistence={showPersistence} showOutlook={showOutlook} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} />
  );
}

export function ActiveForecastPanel(props: ActiveForecastPanelProps): ReactElement {
  const [scrubIdx, setScrubIdx] = useState(Number.MAX_SAFE_INTEGER);
  const [showPersistence, setShowPersistence] = useState(false);
  const [showOutlook, setShowOutlook] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const allIds = props.hydratedSeries.map((s) => s.seriesId);
  const envelope = buildBlendedEnvelope(props.payload, props.hydratedSeries, props.win);
  const kpis = buildSuiteKpis(props.payload, props.hydratedSeries, allIds, envelope, props.win, props.persistenceWqlPct);
  const singleId = props.hydratedSeries.find((s) => s.seriesId === props.singleSeriesId)?.seriesId ?? props.hydratedSeries[0].seriesId;
  const body = <ActiveChartContent props={props} scrubIdx={scrubIdx} showPersistence={showPersistence} showOutlook={showOutlook} onScrubIdx={setScrubIdx} />;
  return (
    <section className="chart-card" aria-label="Active Forecast Workspace" data-active-forecast="1">
      <ActiveToolbar horizon={props.horizon} mode={props.mode} win={props.win} hasDetail24h={props.hydratedSeries.some((s) => s.detail24h.length > 0)} onModeChange={props.onModeChange} onWindowChange={props.onWindowChange} onExpand={() => setExpanded(true)} />
      <SuiteKpiHeader kpis={kpis} />
      {props.mode === "single"
        ? <SingleSeriesPicker allSeries={props.hydratedSeries} singleSeriesId={singleId} showPersistence={showPersistence} showOutlook={showOutlook} onSelectSingleSeries={props.onSelectSingleSeries} onTogglePersistence={() => setShowPersistence((v) => !v)} onToggleOutlook={() => setShowOutlook((v) => !v)} />
        : <MultiSeriesPicker allSeries={props.hydratedSeries} selectedSeriesIds={props.selectedSeriesIds} onToggleSeries={props.onToggleSeries} />}
      {props.loadingTraces && <div className="fc-status-note">Hydrating trace shards…</div>}
      {body}
      <FullscreenModal open={expanded} title={`Active Forecast · ${formatHorizonTitle(props.horizon)} (${props.mode})`} subtitle={`${props.payload.activeForecaster?.forecasterId ?? "Champion"} · ${props.win}`} onClose={() => setExpanded(false)}>
        <div className="chart-card">{body}</div>
      </FullscreenModal>
    </section>
  );
}
