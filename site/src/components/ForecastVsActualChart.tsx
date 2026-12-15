import { useState, type ReactElement } from "react";
import { normalizeTimeZone, type AxisWindow } from "../data/timeFormat";
import type { ActiveForecasterTimelineEntry, ActiveModelSeriesPayload } from "../data/types";
import {
  CHART_H,
  CHART_W,
  PAD_B,
  PAD_L,
  PAD_R,
  PAD_T,
  buildChartModel,
  type ChartModel,
} from "./forecastChartModel";
import {
  buildDetailExceedanceStrip,
  buildDetailPinballModel,
  buildHourlyExceedanceStrip,
  buildHourlyPinballModel,
  type PinballDisplayMode,
  type PinballSwitchInput,
} from "./pinballDiagnostics";
import { PinballDiagnosticsStrip } from "./PinballDiagnosticsStrip";

export interface ForecastVsActualChartProps {
  readonly series: ActiveModelSeriesPayload;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly asOfUtc: number;
  readonly targetQuantile?: number;
  readonly initialWindow?: AxisWindow;
  readonly timeZone?: string;
}

const CHART_WINDOWS: readonly AxisWindow[] = ["24h", "7d", "30d"];
const WINDOW_SECS: Readonly<Record<AxisWindow, number>> = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400 };

function ChartLegend({ window, hasSwitches }: { readonly window: AxisWindow; readonly hasSwitches: boolean }): ReactElement {
  return (
    <div className="chart-legend meta">
      <span className="legend-item">
        <span className="legend-line legend-line--actual" />
        {window === "24h" ? "Exact 5m Actual" : "Hourly Peak Actual"}
      </span>
      <span className="legend-item">
        <span className="legend-line legend-line--forecast" />
        Active Forecaster
      </span>
      {window !== "24h" && (
        <span className="legend-item">
          <span className="legend-swatch" />
          Hourly Min–Max Band
        </span>
      )}
      <span className="legend-item">
        <span className="legend-dot legend-dot--err" />
        5m Exceedance (actual &gt; forecast)
      </span>
      {hasSwitches && (
        <span className="legend-item">
          <span className="legend-line legend-line--switch" />
          Forecaster Switch
        </span>
      )}
    </div>
  );
}

function ForecastSvg({ model, title }: { readonly model: ChartModel; readonly title: string }): ReactElement {
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${CHART_W} ${CHART_H}`} role="img" aria-label={title}>
      {model.yTicks.map((t, i) => (
        <g key={`y-${i}`}>
          <line x1={PAD_L} y1={t.pos} x2={CHART_W - PAD_R} y2={t.pos} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"} />
          <text x={PAD_L - 6} y={t.pos + 3} textAnchor="end" fontSize="10" fill="var(--muted)">{t.label}</text>
        </g>
      ))}
      <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={CHART_H - PAD_B} stroke="var(--border)" strokeWidth="1" />
      {model.bandPaths.map((d, i) => (
        <path key={`band-${i}`} d={d} fill="var(--accent-bg)" stroke="var(--border)" strokeWidth="0.6" />
      ))}
      {model.switches.map((mk) => (
        <g key={mk.key} data-switch-marker={mk.label}>
          <line x1={mk.x} y1={PAD_T} x2={mk.x} y2={CHART_H - PAD_B} stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="4 3" />
          <text x={mk.x + 3} y={PAD_T + 10} fontSize="9" fill="var(--warn)">{mk.label}</text>
          <title>{mk.tooltip}</title>
        </g>
      ))}
      {model.actualPath && <path d={model.actualPath} fill="none" stroke="var(--text)" strokeWidth="1.8" />}
      {model.forecastPath && <path d={model.forecastPath} fill="none" stroke="var(--accent)" strokeWidth="1.8" strokeDasharray="5 3" />}
      {model.exceedances.map((pt) => (
        <circle key={pt.key} cx={pt.x} cy={pt.y} r="3.1" fill="var(--err)" data-exceedance-marker="1">
          <title>{pt.tooltip}</title>
        </circle>
      ))}
      {model.xTicks.map((t, i) => (
        <text
          key={`x-${i}`} x={t.pos} y={CHART_H - 12}
          textAnchor={i === 0 ? "start" : i === model.xTicks.length - 1 ? "end" : "middle"}
          fontSize="10" fill="var(--muted)"
        >
          {t.label}
        </text>
      ))}
      <text x={PAD_L - 6} y={PAD_T - 8} textAnchor="end" fontSize="9" fill="var(--muted)">kW</text>
    </svg>
  );
}

export function ForecastVsActualChart({
  series, timeline, horizonSeconds, asOfUtc, targetQuantile = 0.999, initialWindow = "30d", timeZone,
}: ForecastVsActualChartProps): ReactElement {
  const [window, setWindow] = useState<AxisWindow>(initialWindow);
  const tz = normalizeTimeZone(timeZone);
  const startUtc = asOfUtc - WINDOW_SECS[window];
  const model = buildChartModel(series, timeline, horizonSeconds, asOfUtc, window, tz);
  const showTruncation = window === "30d" && series.exceedancesTruncated;
  const switchInputs: readonly PinballSwitchInput[] = timeline.slice(1).map((entry) => ({
    key: `${entry.effectiveFromUtc}-${entry.forecasterId}`,
    tsUtc: entry.effectiveFromUtc + horizonSeconds,
    label: entry.forecasterId,
  }));
  const strip = window === "24h"
    ? buildDetailExceedanceStrip(series.detail24h, startUtc, asOfUtc, tz)
    : buildHourlyExceedanceStrip(
      series.hourly30d.filter((b) => b.bucketStartUtc + 3600 >= startUtc && b.bucketStartUtc <= asOfUtc),
      startUtc, asOfUtc, tz,
    );
  const buildPinball = (mode: PinballDisplayMode) => (
    window === "24h"
      ? buildDetailPinballModel(series.detail24h, targetQuantile, startUtc, asOfUtc, mode, switchInputs, tz)
      : buildHourlyPinballModel(series.hourly30d, series.exceedances30d, targetQuantile, startUtc, asOfUtc, mode, switchInputs, tz)
  );

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Forecast vs. Actual — {series.label}</h2>
          <p className="meta">
            Stitched by forecast origin time · Axis in local time ({tz})
          </p>
        </div>
        <div className="segmented" role="group" aria-label="Chart time window">
          {CHART_WINDOWS.map((w) => (
            <button
              key={w} type="button"
              className={`seg-btn ${window === w ? "seg-btn--active" : ""}`}
              aria-pressed={window === w}
              onClick={() => setWindow(w)}
            >
              {w}
            </button>
          ))}
        </div>
      </div>
      <ChartLegend window={window} hasSwitches={model.switches.length > 0} />
      {showTruncation && (
        <p className="meta" style={{ marginBottom: "0.5rem" }}>
          Showing top {series.exceedances30d.length.toLocaleString("en-US")} of{" "}
          {series.totalExceedances30d.toLocaleString("en-US")} 5m exceedances by shortfall (all metrics exact 5m).
        </p>
      )}
      {!model.hasData ? (
        <p className="meta">No forecast or actual points in this window yet.</p>
      ) : (
        <>
          <div className="svg-scroll-wrap">
            <ForecastSvg model={model} title={`${series.label} ${window} forecast vs actual chart`} />
          </div>
          <PinballDiagnosticsStrip
            strip={strip}
            buildPinball={buildPinball}
            tau={targetQuantile}
            stepLabel={window === "24h" ? "Per-5m" : "Hourly"}
            titlePrefix={`${series.label} ${window}`}
          />
        </>
      )}
    </section>
  );
}
