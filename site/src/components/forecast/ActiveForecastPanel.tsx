import { useState, type ReactElement } from "react";
import type { ActiveModelPayload, ActiveModelSeriesPayload } from "../../data/types";
import { FullscreenModal } from "../FullscreenModal";
import { seriesColorForIndex } from "../modelsTraceModel";
import { BlendedWqlChart } from "./BlendedWqlChart";
import { coverageTone, formatBreachRatio, formatCovPct, formatHorizonTitle, formatMarginPct, formatWqlPct } from "./formatters";
import type { ActiveForecastMode, HorizonSlug } from "./forecastState";
import { ForwardOutlookChart } from "./ForwardOutlookChart";
import {
  buildBlendedEnvelope,
  buildMultiSeriesTimeline,
  buildSeriesContributions,
  buildSingleSeriesModel,
  buildSuiteKpis,
  isSeriesScored,
  type ForecastWindow,
  type SuiteKpiSummary,
} from "./headroomModel";
import { ContributionStrip, MultiSeriesMarginChart } from "./MultiSeriesMarginChart";
import { buildForwardOutlookModel } from "./outlookModel";
import { SingleSeriesChart } from "./SingleSeriesChart";
import { buildBlendedWqlBuckets } from "./wqlModel";

export interface ActiveForecastPanelProps {
  readonly payload: ActiveModelPayload;
  readonly hydratedSeries: readonly ActiveModelSeriesPayload[];
  readonly horizon: HorizonSlug;
  readonly mode: ActiveForecastMode;
  readonly win: ForecastWindow;
  readonly selectedSeriesIds: readonly string[];
  readonly singleSeriesId: string;
  readonly loadingTraces: boolean;
  readonly timeZone?: string;
  readonly onModeChange: (mode: ActiveForecastMode) => void;
  readonly onWindowChange: (win: ForecastWindow) => void;
  readonly onToggleSeries: (seriesId: string) => void;
  readonly onSelectSeriesIds: (seriesIds: readonly string[]) => void;
  readonly onSelectSingleSeries: (seriesId: string) => void;
  readonly onJumpToSingle: (seriesId: string) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

function SuiteKpiHeader({ kpis }: { readonly kpis: SuiteKpiSummary }): ReactElement {
  const wf = kpis.worstSeries;
  const wfTone = coverageTone(wf?.coveragePct);
  const tightTone = kpis.tightestMarginPct !== null && kpis.tightestMarginPct > 0 ? "err" : "ok";
  return (
    <div className="blended-kpi-strip" data-suite-kpis="1">
      <div className="bkpi"><div className="bkpi-k">Suite GeoMean wQL</div><div className="bkpi-v">{formatWqlPct(kpis.geoMeanWqlPct)}</div><div className="bkpi-s">Equal-weighted suite</div></div>
      <div className="bkpi"><div className="bkpi-k">Pooled Coverage</div><div className="bkpi-v">{formatCovPct(kpis.pooledCoveragePct)}</div><div className="bkpi-s">{formatBreachRatio(kpis.totalBreaches, kpis.totalSlots, kpis.totalAbstainedSlots, true)}</div></div>
      <div className={`bkpi${wfTone === "err" ? " err" : wfTone === "warn" ? " warn" : ""}`}><div className="bkpi-k">Worst-Series Floor</div><div className="bkpi-v">{wf ? `${wf.shortLabel} ${formatCovPct(wf.coveragePct)}` : "—"}</div><div className={`bkpi-s${wfTone === "err" || wfTone === "warn" ? ` ${wfTone}` : ""}`}>{wf ? formatBreachRatio(wf.breaches, wf.slots, wf.abstainedSlots, true) : "—"}</div></div>
      <div className={`bkpi${tightTone === "err" ? " err" : ""}`}><div className="bkpi-k">Tightest Headroom</div><div className="bkpi-v">{formatMarginPct(kpis.tightestMarginPct)}</div><div className={`bkpi-s ${tightTone}`}>{kpis.tightestMarginPct !== null && kpis.tightestMarginPct > 0 ? "Peak breach" : "Max margin"}{kpis.tightestSeriesLabel ? ` (${kpis.tightestSeriesLabel})` : ""}</div></div>
    </div>
  );
}

function modeLabel(mode: ActiveForecastMode, horizon: HorizonSlug): string {
  if (mode === "blended") return "Blended";
  if (mode === "multi") return "Multi-Series";
  if (mode === "single") return "Single";
  return `+${horizon} Outlook`;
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
          {(["blended", "multi", "single", "outlook"] as const).map((m) => (
            <button key={m} type="button" role="tab" aria-selected={mode === m} className={`seg-btn${mode === m ? " active" : ""}`} onClick={() => onModeChange(m)}>
              {modeLabel(m, horizon)}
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
  allSeries, singleSeriesId, horizon, showOutlook, onSelectSingleSeries, onToggleOutlook,
}: {
  readonly allSeries: readonly ActiveModelSeriesPayload[]; readonly singleSeriesId: string;
  readonly horizon: HorizonSlug; readonly showOutlook: boolean;
  readonly onSelectSingleSeries: (id: string) => void; readonly onToggleOutlook: () => void;
}): ReactElement {
  return (
    <div className="series-picker-bar">
      <span className="filter-label">Series</span>
      <select className="select-clean fc-select-series" aria-label="Single load series" value={singleSeriesId} onChange={(e) => onSelectSingleSeries(e.target.value)}>
        {allSeries.map((s) => <option key={s.seriesId} value={s.seriesId}>{s.label}</option>)}
      </select>
      <button type="button" className={`chip-toggle${showOutlook ? " active" : ""}`} aria-pressed={showOutlook} onClick={onToggleOutlook}>{`+${horizon} Outlook`}</button>
    </div>
  );
}

function SuiteScopeBar({
  allSeries, win, onJumpToSingle,
}: {
  readonly allSeries: readonly ActiveModelSeriesPayload[]; readonly win: ForecastWindow;
  readonly onJumpToSingle: (id: string) => void;
}): ReactElement {
  const scoredCount = allSeries.filter((s) => isSeriesScored(s, win)).length;
  const warmingCount = allSeries.length - scoredCount;
  return (
    <div className="series-picker-bar" role="region" aria-label="Blended suite scope" data-suite-scope-bar="1">
      <span className="filter-label">{`Suite: ${scoredCount}/${allSeries.length} scored`}</span>
      {warmingCount > 0 && <span className="pill pill--muted" title="Awaiting matured forecasts for this horizon">{`${warmingCount} warming up`}</span>}
      {allSeries.map((s, idx) => {
        const scored = isSeriesScored(s, win);
        return (
          <button key={s.seriesId} type="button" className={`chip-toggle${scored ? " active" : " fc-chip-warming"}`} title={scored ? `Inspect ${s.label} in Single view` : "Awaiting matured forecasts for this horizon"} onClick={() => onJumpToSingle(s.seriesId)}>
            <span className="chip-dot" style={{ background: seriesColorForIndex(idx) }} />
            <span>{s.shortLabel}</span>
            {!scored && <span className="fc-warming-tag">(warming)</span>}
          </button>
        );
      })}
    </div>
  );
}

function MultiSeriesPicker({ allSeries, win, mode, selectedSeriesIds, onToggleSeries, onSelectSeriesIds }: {
  readonly allSeries: readonly ActiveModelSeriesPayload[]; readonly win: ForecastWindow;
  readonly mode: "multi" | "outlook";
  readonly selectedSeriesIds: readonly string[]; readonly onToggleSeries: (id: string) => void;
  readonly onSelectSeriesIds: (ids: readonly string[]) => void;
}): ReactElement {
  const scoredIds = allSeries.filter((s) => isSeriesScored(s, win)).map((s) => s.seriesId);
  const selectAllIds = mode === "outlook" ? allSeries.map((s) => s.seriesId) : scoredIds;
  const atMin = selectedSeriesIds.length <= Math.min(2, allSeries.length);
  const label = mode === "outlook"
    ? `Series (${selectedSeriesIds.length}/${allSeries.length})`
    : `Series (${selectedSeriesIds.length}/${scoredIds.length} scored)`;
  return (
    <div className="series-picker-bar" role="group" aria-label="Series multi-select" data-multi-picker="1">
      <span className="filter-label">{label}</span>
      {selectAllIds.length > selectedSeriesIds.length && (
        <button type="button" className="btn-link fc-select-all-btn" onClick={() => onSelectSeriesIds(selectAllIds)}>Select all</button>
      )}
      {allSeries.map((s, idx) => {
        const active = selectedSeriesIds.includes(s.seriesId);
        const scored = isSeriesScored(s, win);
        return (
          <button key={s.seriesId} type="button" className={`chip-toggle${active ? " active" : ""}${!scored ? " fc-chip-warming" : ""}`} aria-pressed={active} disabled={active && atMin} title={scored ? s.label : (mode === "outlook" ? `${s.label} · Projected forward outlook (warming)` : "Awaiting matured forecasts for this horizon")} onClick={() => onToggleSeries(s.seriesId)}>
            <span className="chip-dot" style={{ background: seriesColorForIndex(idx) }} />
            <span>{s.shortLabel}</span>
            {!scored && <span className="fc-warming-tag">(warming)</span>}
          </button>
        );
      })}
    </div>
  );
}

function ActiveChartContent({
  props, scrubIdx, showOutlook, onScrubIdx,
}: {
  readonly props: ActiveForecastPanelProps; readonly scrubIdx: number;
  readonly showOutlook: boolean; readonly onScrubIdx: (i: number) => void;
}): ReactElement {
  const allIds = props.hydratedSeries.map((s) => s.seriesId);
  const scoredSeries = props.hydratedSeries.filter((s) => isSeriesScored(s, props.win));
  const blendedSeries = scoredSeries.length > 0 ? scoredSeries : props.hydratedSeries;
  const selected = props.hydratedSeries.filter((s) => props.selectedSeriesIds.includes(s.seriesId));
  const activeMulti = selected.length > 0 ? selected : blendedSeries;
  const single = props.hydratedSeries.find((s) => s.seriesId === props.singleSeriesId) ?? props.hydratedSeries[0];
  if (props.mode === "blended") {
    return (
      <>
        <BlendedWqlChart buckets={buildBlendedWqlBuckets(props.payload, blendedSeries, props.win)} timeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} win={props.win} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} />
        <ContributionStrip contributions={buildSeriesContributions(blendedSeries, allIds, props.win)} onJumpToSingle={props.onJumpToSingle} />
      </>
    );
  }
  if (props.mode === "multi") {
    return (
      <MultiSeriesMarginChart timeline={buildMultiSeriesTimeline(activeMulti, allIds, props.win, props.payload.asOfUtc)} forecasterTimeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} win={props.win} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} onJumpToSingle={props.onJumpToSingle} />
    );
  }
  if (props.mode === "outlook") {
    return (
      <ForwardOutlookChart model={buildForwardOutlookModel(activeMulti, allIds, props.win, props.payload.asOfUtc)} timeline={props.payload.timeline} horizon={props.horizon} horizonSeconds={props.payload.horizonSeconds} win={props.win} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} onJumpToSingle={props.onJumpToSingle} />
    );
  }
  return (
    <SingleSeriesChart model={buildSingleSeriesModel(single, props.win, props.payload.asOfUtc, props.payload.targetQuantile, showOutlook)} timeline={props.payload.timeline} horizonSeconds={props.payload.horizonSeconds} seriesLabel={single.label} win={props.win} showOutlook={showOutlook} scrubIndex={scrubIdx} timeZone={props.timeZone} onScrubIndex={onScrubIdx} onScrubLockChange={props.onScrubLockChange} />
  );
}

export function ActiveForecastPanel(props: ActiveForecastPanelProps): ReactElement {
  const [scrubIdx, setScrubIdx] = useState(Number.MAX_SAFE_INTEGER);
  const [showOutlook, setShowOutlook] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const allIds = props.hydratedSeries.map((s) => s.seriesId);
  const scored = props.hydratedSeries.filter((s) => isSeriesScored(s, props.win));
  const envelope = buildBlendedEnvelope(props.payload, scored.length > 0 ? scored : props.hydratedSeries, props.win);
  const kpis = buildSuiteKpis(props.payload, props.hydratedSeries, allIds, envelope, props.win);
  const singleId = props.hydratedSeries.find((s) => s.seriesId === props.singleSeriesId)?.seriesId ?? props.hydratedSeries[0].seriesId;
  const body = <ActiveChartContent props={props} scrubIdx={scrubIdx} showOutlook={showOutlook} onScrubIdx={setScrubIdx} />;
  return (
    <section className="chart-card" aria-label="Active Forecast Workspace" data-active-forecast="1">
      <ActiveToolbar horizon={props.horizon} mode={props.mode} win={props.win} hasDetail24h={props.hydratedSeries.some((s) => s.detail24h.length > 0)} onModeChange={props.onModeChange} onWindowChange={props.onWindowChange} onExpand={() => setExpanded(true)} />
      <SuiteKpiHeader kpis={kpis} />
      {props.mode === "single"
        ? <SingleSeriesPicker allSeries={props.hydratedSeries} singleSeriesId={singleId} horizon={props.horizon} showOutlook={showOutlook} onSelectSingleSeries={props.onSelectSingleSeries} onToggleOutlook={() => setShowOutlook((v) => !v)} />
        : (props.mode === "multi" || props.mode === "outlook")
          ? <MultiSeriesPicker allSeries={props.hydratedSeries} win={props.win} mode={props.mode} selectedSeriesIds={props.selectedSeriesIds} onToggleSeries={props.onToggleSeries} onSelectSeriesIds={props.onSelectSeriesIds} />
          : <SuiteScopeBar allSeries={props.hydratedSeries} win={props.win} onJumpToSingle={props.onJumpToSingle} />}
      {props.loadingTraces && <div className="fc-status-note">Hydrating trace shards…</div>}
      {body}
      <FullscreenModal open={expanded} title={`Active Forecast · ${formatHorizonTitle(props.horizon)} (${modeLabel(props.mode, props.horizon)})`} subtitle={`${props.payload.activeForecaster?.forecasterId ?? "Champion"} · ${props.win}`} onClose={() => setExpanded(false)}>
        <div className="chart-card">{body}</div>
      </FullscreenModal>
    </section>
  );
}
