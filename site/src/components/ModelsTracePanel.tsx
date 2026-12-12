/**
 * Local-time SVG Forecast vs. Actual trace panel for `ModelsPage` (`#/models`).
 *
 * User docs:
 *   Renders either the 5-minute `detailTail` (with optional persistence baseline
 *   and exceedance markers) or the `hourly` min–max envelope + peak actual vs.
 *   paired forecast + explicit exceedance markers, with a truncation notice
 *   whenever `exceedancesTruncated` is true.
 *
 * Maintainer docs:
 *   Depends on `./modelsLeaderboard`, `./modelsTraceModel`, and
 *   `../data/{timeFormat,types}`. Uses `:root` CSS custom properties exclusively.
 */
import type { ReactElement } from "react";
import { normalizeTimeZone } from "../data/timeFormat";
import type { ModelsTrace } from "../data/types";
import { formatHorizonLabel } from "./modelsLeaderboard";
import {
  TRACE_H, TRACE_PAD_B, TRACE_PAD_L, TRACE_PAD_R, TRACE_PAD_T, TRACE_W,
  buildTraceChartModel, type TraceChartModel, type TraceViewMode,
} from "./modelsTraceModel";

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
      {model.exceedances.map((pt) => (
        <circle key={pt.key} cx={pt.x} cy={pt.y} r="3.1" fill="var(--err)" data-exceedance-marker="1"><title>{pt.tooltip}</title></circle>
      ))}
      {model.xTicks.map((t, i) => (
        <text key={`x-${i}`} x={t.pos} y={TRACE_H - 12} textAnchor={i === 0 ? "start" : i === model.xTicks.length - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">{t.label}</text>
      ))}
      <text x={TRACE_PAD_L - 6} y={TRACE_PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">kW</text>
    </svg>
  );
}

export function ModelsTracePanel({
  trace, viewMode, onViewModeChange, timeZone,
}: {
  readonly trace: ModelsTrace | null;
  readonly viewMode: TraceViewMode;
  readonly onViewModeChange: (mode: TraceViewMode) => void;
  readonly timeZone?: string;
}): ReactElement | null {
  if (!trace) return null;
  const tz = normalizeTimeZone(timeZone);
  const model = buildTraceChartModel(trace, viewMode, tz);
  const title = `Forecast vs. Actual — ${trace.modelAlias} (${trace.seriesId})`;
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          <p className="meta">
            {formatHorizonLabel(trace.horizonSeconds)} · τ={trace.targetQuantile} · Axis in local time ({tz})
          </p>
        </div>
        <div className="segmented" role="group" aria-label="Trace resolution">
          <button type="button" className={`seg-btn ${viewMode === "detail" ? "seg-btn--active" : ""}`} aria-pressed={viewMode === "detail"} onClick={() => onViewModeChange("detail")}>5m Detail</button>
          <button type="button" className={`seg-btn ${viewMode === "hourly" ? "seg-btn--active" : ""}`} aria-pressed={viewMode === "hourly"} onClick={() => onViewModeChange("hourly")}>Hourly Envelope</button>
        </div>
      </div>
      <div className="chart-legend meta">
        <span className="legend-item"><span className="legend-line legend-line--actual" />{viewMode === "detail" ? "5m Actual" : "Hourly Peak Actual"}</span>
        <span className="legend-item"><span className="legend-line legend-line--forecast" />Forecast</span>
        {model.baselinePath && <span className="legend-item"><span className="legend-line legend-line--baseline" />Persistence Baseline</span>}
        {viewMode === "hourly" && <span className="legend-item"><span className="legend-swatch" />Hourly Min–Max Band</span>}
        <span className="legend-item"><span className="legend-dot legend-dot--err" />Exceedance (actual &gt; forecast)</span>
      </div>
      {trace.exceedancesTruncated && (
        <p className="meta" style={{ marginBottom: "0.5rem" }}>
          Showing top {trace.exceedances.length.toLocaleString("en-US")} of {trace.totalExceedances.toLocaleString("en-US")} exceedances by shortfall.
        </p>
      )}
      {!model.hasData ? (
        <p className="meta">No trace points available in this view mode.</p>
      ) : (
        <TraceSvg model={model} title={title} />
      )}
    </section>
  );
}
