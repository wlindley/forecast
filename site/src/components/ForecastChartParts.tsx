import type { ReactElement } from "react";
import type { AxisWindow } from "../data/timeFormat";
import type { ActiveModelSeriesPayload } from "../data/types";
import {
  CHART_H, CHART_W, PAD_B, PAD_L, PAD_R, PAD_T,
  type ActiveOverlayChartModel, type ChartModel,
} from "./forecastChartModel";
import { seriesColorForIndex } from "./modelsTraceModel";

export function ChartLegend({
  window, hasSwitches, hasForward, overlayCurves,
}: {
  readonly window: AxisWindow;
  readonly hasSwitches: boolean;
  readonly hasForward: boolean;
  readonly overlayCurves?: readonly {
    readonly seriesId: string;
    readonly shortLabel: string;
    readonly color: string;
    readonly peakAbsActualKw: number | null;
  }[];
}): ReactElement {
  return (
    <div className="chart-legend meta">
      {overlayCurves ? (
        <>
          {overlayCurves.map((c) => (
            <span key={c.seriesId} className="legend-item">
              <span className="series-dot" style={{ background: c.color }} />
              {c.shortLabel}
              {c.peakAbsActualKw !== null ? ` (peak ${Math.round(c.peakAbsActualKw).toLocaleString("en-US")} kW)` : ""}
            </span>
          ))}
          <span className="legend-item">Solid = Actual · Dashed = Forecast</span>
        </>
      ) : (
        <>
          <span className="legend-item"><span className="legend-line legend-line--actual" />{window === "24h" ? "Exact 5m Actual" : "Hourly Peak Actual"}</span>
          <span className="legend-item"><span className="legend-line legend-line--forecast" />Active Forecaster</span>
          {window !== "24h" && <span className="legend-item"><span className="legend-swatch" />Hourly Min–Max Band</span>}
        </>
      )}
      {hasForward && <span className="legend-item"><span className="legend-line legend-line--outlook" />Forward Outlook</span>}
      {hasSwitches && <span className="legend-item"><span className="legend-line legend-line--switch" />Forecaster Switch</span>}
    </div>
  );
}

function SvgAxesAndNow({
  yTicks, xTicks, switches, nowX, unitLabel,
}: {
  readonly yTicks: readonly { readonly pos: number; readonly label: string }[];
  readonly xTicks: readonly { readonly pos: number; readonly label: string }[];
  readonly switches: readonly { readonly key: string; readonly x: number; readonly label: string; readonly tooltip: string }[];
  readonly nowX: number | null;
  readonly unitLabel: string;
}): ReactElement {
  return (
    <>
      {nowX !== null && (
        <g data-forward-zone="1">
          <rect x={nowX} y={PAD_T} width={Math.max(0, CHART_W - PAD_R - nowX)} height={CHART_H - PAD_T - PAD_B} fill="var(--accent-bg)" fillOpacity="0.65" />
          <line x1={nowX} y1={PAD_T} x2={nowX} y2={CHART_H - PAD_B} stroke="var(--accent)" strokeWidth="1.2" strokeDasharray="3 3" />
          <text x={nowX + 4} y={PAD_T + 10} fontSize="9" fill="var(--accent)">Now →</text>
        </g>
      )}
      {yTicks.map((t, i) => (
        <g key={`y-${i}`}>
          <line x1={PAD_L} y1={t.pos} x2={CHART_W - PAD_R} y2={t.pos} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={PAD_L - 6} y={t.pos + 3} textAnchor="end" fontSize="10" fill="var(--muted)">{t.label}</text>
        </g>
      ))}
      <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={CHART_H - PAD_B} stroke="var(--border)" strokeWidth="1" />
      {switches.map((mk) => (
        <g key={mk.key} data-switch-marker={mk.label}>
          <line x1={mk.x} y1={PAD_T} x2={mk.x} y2={CHART_H - PAD_B} stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="4 3" />
          <text x={mk.x + 3} y={PAD_T + 10} fontSize="9" fill="var(--warn)">{mk.label}</text>
          <title>{mk.tooltip}</title>
        </g>
      ))}
      {xTicks.map((t, i) => (
        <text key={`x-${i}`} x={t.pos} y={CHART_H - 12} textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">
          {t.label}
        </text>
      ))}
      <text x={PAD_L - 6} y={PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">{unitLabel}</text>
    </>
  );
}

export function ForecastSvg({ model, title }: { readonly model: ChartModel; readonly title: string }): ReactElement {
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${CHART_W} ${CHART_H}`} role="img" aria-label={title}>
      <SvgAxesAndNow yTicks={model.yTicks} xTicks={model.xTicks} switches={model.switches} nowX={model.nowX} unitLabel="kW" />
      {model.bandPaths.map((d, i) => <path key={`band-${i}`} d={d} fill="var(--accent-bg)" stroke="var(--border)" strokeWidth="0.6" />)}
      {model.actualPath && <path d={model.actualPath} fill="none" stroke="var(--text)" strokeWidth="1.8" />}
      {model.forecastPath && <path d={model.forecastPath} fill="none" stroke="var(--accent)" strokeWidth="1.8" strokeDasharray="5 3" />}
      {model.outlookPath && <path d={model.outlookPath} fill="none" stroke="var(--accent)" strokeWidth="2" strokeDasharray="2 3" data-forward-outlook="1" />}
    </svg>
  );
}

export function OverlayForecastSvg({ model, title }: { readonly model: ActiveOverlayChartModel; readonly title: string }): ReactElement {
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${CHART_W} ${CHART_H}`} role="img" aria-label={title} data-overlay-chart="1">
      <SvgAxesAndNow yTicks={model.yTicks} xTicks={model.xTicks} switches={model.switches} nowX={model.nowX} unitLabel="% peak" />
      {model.peakRefY !== null && (
        <line x1={PAD_L} y1={model.peakRefY} x2={CHART_W - PAD_R} y2={model.peakRefY} stroke="var(--muted)" strokeWidth="0.9" strokeDasharray="3 3" />
      )}
      {model.curves.map((c) => (
        <g key={c.seriesId} data-overlay-series={c.seriesId}>
          {c.actualPath && <path d={c.actualPath} fill="none" stroke={c.color} strokeWidth="1.7" />}
          {c.forecastPath && <path d={c.forecastPath} fill="none" stroke={c.color} strokeWidth="1.6" strokeDasharray="5 3" strokeOpacity="0.85" />}
          {c.outlookPath && <path d={c.outlookPath} fill="none" stroke={c.color} strokeWidth="1.8" strokeDasharray="2 3" data-forward-outlook="1" />}
        </g>
      ))}
    </svg>
  );
}

export function SeriesTogglePanel({
  allSeries, selectedIds, onToggle, onSolo, onSelectAll,
}: {
  readonly allSeries: readonly ActiveModelSeriesPayload[];
  readonly selectedIds: ReadonlySet<string>;
  readonly onToggle?: (seriesId: string) => void;
  readonly onSolo?: (seriesId: string) => void;
  readonly onSelectAll?: () => void;
}): ReactElement {
  const isOverlay = selectedIds.size > 1;
  return (
    <aside className="series-toggle-panel" aria-label="Series on Graph">
      <div className="series-panel-head">
        <strong>Series on Graph</strong>
        {onSelectAll && (
          <button type="button" className="btn-link" onClick={onSelectAll} disabled={selectedIds.size === allSeries.length}>All</button>
        )}
      </div>
      <div className="meta series-mode-note">{isOverlay ? "Overlay (% peak)" : "Single series (kW)"}</div>
      <div className="series-toggle-list">
        {allSeries.map((s, idx) => {
          const checked = selectedIds.has(s.seriesId);
          const color = seriesColorForIndex(idx);
          const cov = s.windows["30d"].coveragePct;
          const wql = s.windows["30d"].normalizedPinballPct;
          return (
            <div key={s.seriesId} className={`series-toggle-item ${checked ? "series-toggle-item--active" : ""}`}>
              <label className="series-toggle-label">
                <input
                  type="checkbox" checked={checked}
                  disabled={checked && selectedIds.size <= 1}
                  onChange={() => onToggle?.(s.seriesId)}
                />
                <span className="series-dot" style={{ background: color }} />
                <span className="series-toggle-name">{s.shortLabel}</span>
              </label>
              <div className="series-toggle-meta">
                <span className="mono meta">
                  {cov === null ? "n/a" : `${cov.toFixed(2)}%`} · {wql === null ? "n/a" : `${wql.toFixed(3)}%`}
                </span>
                {onSolo && (
                  <button type="button" className="btn-link" onClick={() => onSolo(s.seriesId)} title={`Show only ${s.shortLabel}`}>
                    Solo
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
