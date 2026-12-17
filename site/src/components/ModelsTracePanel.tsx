import { useState, type ReactElement } from "react";
import { normalizeTimeZone } from "../data/timeFormat";
import type { ModelsTrace } from "../data/types";
import { formatHorizonLabel, shortSeriesLabel } from "./modelsLeaderboard";
import {
  TRACE_H, TRACE_PAD_B, TRACE_PAD_L, TRACE_PAD_R, TRACE_PAD_T, TRACE_W,
  buildOverlayTraceChartModel, buildTraceChartModel, seriesColorForIndex, seriesTintBgForIndex,
  type OverlayTraceChartModel, type TraceChartModel, type TraceViewMode,
} from "./modelsTraceModel";
import {
  buildCombinedWqlModel,
  buildDetailExceedanceStrip,
  buildDetailPinballModel,
  buildHourlyExceedanceStrip,
  buildHourlyPinballModel,
  buildOverlayExceedanceStrips,
  type CombinedWqlSeriesInput,
  type PinballDisplayMode,
} from "./pinballDiagnostics";
import { AlignedChartsScroll, OverlayPinballDiagnosticsStrip, PinballDiagnosticsStrip } from "./PinballDiagnosticsStrip";

function TraceSvg({ model, title }: { readonly model: TraceChartModel; readonly title: string }): ReactElement {
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${TRACE_W} ${TRACE_H}`} role="img" aria-label={title}>
      {model.yTicks.map((t, i) => (
        <g key={`y-${i}`}>
          <line x1={TRACE_PAD_L} y1={t.pos} x2={TRACE_W - TRACE_PAD_R} y2={t.pos} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={TRACE_PAD_L - 6} y={t.pos + 3} textAnchor="end" fontSize="10" fill="var(--muted)">{t.label}</text>
        </g>
      ))}
      <line x1={TRACE_PAD_L} y1={TRACE_PAD_T} x2={TRACE_PAD_L} y2={TRACE_H - TRACE_PAD_B} stroke="var(--border)" strokeWidth="1" />
      {model.bandPaths.map((d, i) => <path key={`band-${i}`} d={d} fill="var(--accent-bg)" stroke="var(--border)" strokeWidth="0.6" />)}
      {model.baselinePath && <path d={model.baselinePath} fill="none" stroke="var(--muted)" strokeWidth="1.2" strokeDasharray="3 3" />}
      {model.actualPath && <path d={model.actualPath} fill="none" stroke="var(--text)" strokeWidth="1.8" />}
      {model.forecastPath && <path d={model.forecastPath} fill="none" stroke="var(--accent)" strokeWidth="1.8" strokeDasharray="5 3" />}
      {model.xTicks.map((t, i) => (
        <text key={`x-${i}`} x={t.pos} y={TRACE_H - 12} textAnchor={i === 0 ? "start" : i === model.xTicks.length - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">{t.label}</text>
      ))}
      <text x={TRACE_PAD_L - 6} y={TRACE_PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">kW</text>
    </svg>
  );
}

function OverlayTraceSvg({ model, title }: { readonly model: OverlayTraceChartModel; readonly title: string }): ReactElement {
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${TRACE_W} ${TRACE_H}`} role="img" aria-label={title} data-overlay-chart="1">
      {model.yTicks.map((t, i) => (
        <g key={`y-${i}`}>
          <line x1={TRACE_PAD_L} y1={t.pos} x2={TRACE_W - TRACE_PAD_R} y2={t.pos} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={TRACE_PAD_L - 6} y={t.pos + 3} textAnchor="end" fontSize="10" fill="var(--muted)">{t.label}</text>
        </g>
      ))}
      {model.peakRefY !== null && (
        <line
          x1={TRACE_PAD_L} y1={model.peakRefY} x2={TRACE_W - TRACE_PAD_R} y2={model.peakRefY}
          stroke="var(--muted)" strokeWidth="0.9" strokeDasharray="4 4" opacity="0.55" data-peak-ref="1"
        />
      )}
      <line x1={TRACE_PAD_L} y1={TRACE_PAD_T} x2={TRACE_PAD_L} y2={TRACE_H - TRACE_PAD_B} stroke="var(--border)" strokeWidth="1" />
      {model.curves.map((curve) => (
        <g key={curve.seriesId} data-overlay-series={curve.seriesId}>
          {curve.actualPath && <path d={curve.actualPath} fill="none" stroke={curve.color} strokeWidth="1.8" />}
          {curve.forecastPath && <path d={curve.forecastPath} fill="none" stroke={curve.color} strokeWidth="1.6" strokeDasharray="5 3" opacity="0.85" />}
        </g>
      ))}
      {model.xTicks.map((t, i) => (
        <text key={`x-${i}`} x={t.pos} y={TRACE_H - 12} textAnchor={i === 0 ? "start" : i === model.xTicks.length - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">{t.label}</text>
      ))}
      <text x={TRACE_PAD_L - 6} y={TRACE_PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">% peak</text>
    </svg>
  );
}

function SeriesPicker({
  seriesIds, selectedSeriesId, onSelectSeries,
}: {
  readonly seriesIds: readonly string[];
  readonly selectedSeriesId: string | null;
  readonly onSelectSeries: (seriesId: string | null) => void;
}): ReactElement | null {
  if (seriesIds.length <= 1) return null;
  return (
    <div className="segmented" role="group" aria-label="Trace series">
      <button
        type="button"
        className={`seg-btn ${selectedSeriesId === null ? "seg-btn--active" : ""}`}
        aria-pressed={selectedSeriesId === null}
        onClick={() => onSelectSeries(null)}
      >
        All Series (Overlay)
      </button>
      {seriesIds.map((sid) => (
        <button
          key={sid}
          type="button"
          className={`seg-btn mono ${selectedSeriesId === sid ? "seg-btn--active" : ""}`}
          aria-pressed={selectedSeriesId === sid}
          onClick={() => onSelectSeries(sid)}
        >
          {sid}
        </button>
      ))}
    </div>
  );
}

function OverlayLegend({
  seriesIds, colorBySeries, hiddenSeries, onToggleSeries,
}: {
  readonly seriesIds: readonly string[];
  readonly colorBySeries: ReadonlyMap<string, string>;
  readonly hiddenSeries: ReadonlySet<string>;
  readonly onToggleSeries: (seriesId: string) => void;
}): ReactElement {
  return (
    <div className="chart-legend meta">
      {seriesIds.map((sid, idx) => {
        const hidden = hiddenSeries.has(sid);
        const color = colorBySeries.get(sid) ?? "var(--accent)";
        const tintBg = seriesTintBgForIndex(idx);
        return (
          <button
            key={sid}
            type="button"
            className={`series-chip ${hidden ? "series-chip--muted" : ""}`}
            style={hidden ? undefined : { background: tintBg, borderColor: color }}
            aria-pressed={!hidden}
            data-overlay-toggle={sid}
            onClick={() => onToggleSeries(sid)}
          >
            <span className="legend-dot" style={{ background: color }} />
            <span className="mono">{sid}</span>
            <span>(solid actual / dashed forecast)</span>
          </button>
        );
      })}
    </div>
  );
}

export function ModelsTracePanel({
  traces, selectedSeriesId, onSelectSeries, viewMode, onViewModeChange, timeZone, initialHiddenSeries = [],
}: {
  readonly traces: readonly ModelsTrace[];
  readonly selectedSeriesId: string | null;
  readonly onSelectSeries: (seriesId: string | null) => void;
  readonly viewMode: TraceViewMode;
  readonly onViewModeChange: (mode: TraceViewMode) => void;
  readonly timeZone?: string;
  readonly initialHiddenSeries?: readonly string[];
}): ReactElement | null {
  const [hiddenSeries, setHiddenSeries] = useState<ReadonlySet<string>>(() => new Set(initialHiddenSeries));
  if (traces.length === 0) return null;

  const tz = normalizeTimeZone(timeZone);
  const sortedTraces = [...traces].sort((a, b) => a.seriesId.localeCompare(b.seriesId));
  const seriesIds = [...new Set(sortedTraces.map((t) => t.seriesId))];
  const colorBySeries = new Map(seriesIds.map((sid, i) => [sid, seriesColorForIndex(i)]));
  const isOverlay = seriesIds.length > 1 && selectedSeriesId === null;
  const activeTrace = sortedTraces.find((t) => t.seriesId === selectedSeriesId) ?? sortedTraces[0];
  const title = isOverlay
    ? `Forecast vs. Actual — ${activeTrace.modelAlias}`
    : `Forecast vs. Actual — ${activeTrace.modelAlias} (${activeTrace.seriesId})`;

  const toggleSeries = (sid: string): void => {
    setHiddenSeries((prev) => {
      const next = new Set(prev);
      if (next.has(sid)) next.delete(sid);
      else next.add(sid);
      return next;
    });
  };

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          <p className="meta">
            {formatHorizonLabel(activeTrace.horizonSeconds)} · τ={activeTrace.targetQuantile}
            {isOverlay ? " · Normalized (% of series max actual)" : ""} · Axis in local time ({tz})
          </p>
        </div>
        <div className="filter-bar">
          <SeriesPicker seriesIds={seriesIds} selectedSeriesId={selectedSeriesId} onSelectSeries={onSelectSeries} />
          <div className="segmented" role="group" aria-label="Trace resolution">
            <button type="button" className={`seg-btn ${viewMode === "detail" ? "seg-btn--active" : ""}`} aria-pressed={viewMode === "detail"} onClick={() => onViewModeChange("detail")}>5m Detail</button>
            <button type="button" className={`seg-btn ${viewMode === "hourly" ? "seg-btn--active" : ""}`} aria-pressed={viewMode === "hourly"} onClick={() => onViewModeChange("hourly")}>Hourly Envelope</button>
          </div>
        </div>
      </div>
      {isOverlay ? (
        <OverlayTraceBody
          traces={sortedTraces.filter((t) => !hiddenSeries.has(t.seriesId))}
          seriesIds={seriesIds}
          colorBySeries={colorBySeries}
          hiddenSeries={hiddenSeries}
          onToggleSeries={toggleSeries}
          viewMode={viewMode}
          title={title}
          timeZone={tz}
        />
      ) : (
        <SingleTraceBody trace={activeTrace} viewMode={viewMode} title={title} timeZone={tz} />
      )}
    </section>
  );
}

function OverlayTraceBody({
  traces, seriesIds, colorBySeries, hiddenSeries, onToggleSeries, viewMode, title, timeZone,
}: {
  readonly traces: readonly ModelsTrace[];
  readonly seriesIds: readonly string[];
  readonly colorBySeries: ReadonlyMap<string, string>;
  readonly hiddenSeries: ReadonlySet<string>;
  readonly onToggleSeries: (seriesId: string) => void;
  readonly viewMode: TraceViewMode;
  readonly title: string;
  readonly timeZone: string;
}): ReactElement {
  const model = buildOverlayTraceChartModel(traces, viewMode, colorBySeries, timeZone);
  const seriesInputs: readonly CombinedWqlSeriesInput[] = traces.map((t, idx) => ({
    seriesId: t.seriesId,
    shortLabel: shortSeriesLabel(t.seriesId),
    color: colorBySeries.get(t.seriesId) ?? seriesColorForIndex(idx),
    detailPoints: t.detailTail,
    hourlyBuckets: t.hourly,
    exceedances: t.exceedances,
  }));
  const tau = traces[0]?.targetQuantile ?? 0.999;
  const strips = buildOverlayExceedanceStrips(seriesInputs, viewMode, model.startUtc, model.endUtc, timeZone);
  const buildCombinedWql = (mode: PinballDisplayMode) => (
    buildCombinedWqlModel(seriesInputs, viewMode, tau, model.startUtc, model.endUtc, mode, timeZone)
  );
  return (
    <>
      <OverlayLegend
        seriesIds={seriesIds}
        colorBySeries={colorBySeries}
        hiddenSeries={hiddenSeries}
        onToggleSeries={onToggleSeries}
      />
      {!model.hasData ? (
        <p className="meta">No trace points available in this view mode.</p>
      ) : (
        <AlignedChartsScroll>
          <OverlayTraceSvg model={model} title={title} />
          <OverlayPinballDiagnosticsStrip
            strips={strips}
            buildCombinedWql={buildCombinedWql}
            tau={tau}
            stepLabel={viewMode === "detail" ? "Per-5m" : "Hourly"}
            titlePrefix={`${traces[0].modelAlias} overlay`}
          />
        </AlignedChartsScroll>
      )}
    </>
  );
}

function SingleTraceBody({
  trace, viewMode, title, timeZone,
}: {
  readonly trace: ModelsTrace;
  readonly viewMode: TraceViewMode;
  readonly title: string;
  readonly timeZone: string;
}): ReactElement {
  const model = buildTraceChartModel(trace, viewMode, timeZone);
  const startUtc = viewMode === "detail"
    ? (trace.detailTail.length > 0 ? trace.detailTail[0].tsUtc : 0)
    : (trace.hourly.length > 0 ? trace.hourly[0].bucketStartUtc : 0);
  const endUtc = viewMode === "detail"
    ? (trace.detailTail.length > 0 ? trace.detailTail[trace.detailTail.length - 1].tsUtc : 3600)
    : (trace.hourly.length > 0 ? trace.hourly[trace.hourly.length - 1].bucketStartUtc + 3600 : 3600);
  const strip = viewMode === "detail"
    ? buildDetailExceedanceStrip(trace.detailTail, startUtc, endUtc, timeZone)
    : buildHourlyExceedanceStrip(trace.hourly, startUtc, endUtc, timeZone);
  const buildPinball = (mode: PinballDisplayMode) => (
    viewMode === "detail"
      ? buildDetailPinballModel(trace.detailTail, trace.targetQuantile, startUtc, endUtc, mode, [], timeZone)
      : buildHourlyPinballModel(trace.hourly, trace.exceedances, trace.targetQuantile, startUtc, endUtc, mode, [], timeZone)
  );
  return (
    <>
      <div className="chart-legend meta">
        <span className="legend-item"><span className="legend-line legend-line--actual" />{viewMode === "detail" ? "5m Actual" : "Hourly Peak Actual"}</span>
        <span className="legend-item"><span className="legend-line legend-line--forecast" />Forecast</span>
        {model.baselinePath && <span className="legend-item"><span className="legend-line legend-line--baseline" />Persistence Baseline</span>}
        {viewMode === "hourly" && <span className="legend-item"><span className="legend-swatch" />Hourly Min–Max Band</span>}
      </div>
      {!model.hasData ? (
        <p className="meta">No trace points available in this view mode.</p>
      ) : (
        <AlignedChartsScroll>
          <TraceSvg model={model} title={title} />
          <PinballDiagnosticsStrip
            strip={strip}
            buildPinball={buildPinball}
            tau={trace.targetQuantile}
            stepLabel={viewMode === "detail" ? "Per-5m" : "Hourly"}
            titlePrefix={`${trace.modelAlias} ${trace.seriesId}`}
          />
        </AlignedChartsScroll>
      )}
    </>
  );
}
