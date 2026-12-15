import { useState, type ReactElement } from "react";
import {
  DIAG_PAD_L,
  DIAG_PAD_R,
  DIAG_W,
  PINBALL_H,
  PINBALL_PAD_B,
  PINBALL_PAD_T,
  STRIP_BAR_H,
  STRIP_BAR_Y,
  STRIP_H,
  type ExceedanceStripModel,
  type PinballChartModel,
  type PinballDisplayMode,
  type PinballSwitchLine,
} from "./pinballDiagnostics";

function fmtKw(v: number | null): string {
  if (v === null) return "n/a";
  const abs = Math.abs(v);
  const digits = abs >= 100 ? 1 : abs >= 10 ? 2 : 3;
  return `${v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })} kW`;
}

function ExceedanceStripSvg({
  strip, switches, title,
}: {
  readonly strip: ExceedanceStripModel;
  readonly switches: readonly PinballSwitchLine[];
  readonly title: string;
}): ReactElement {
  const trackW = DIAG_W - DIAG_PAD_L - DIAG_PAD_R;
  return (
    <svg className="forecast-svg" viewBox={`0 0 ${DIAG_W} ${STRIP_H}`} role="img" aria-label={title} data-exceedance-strip="1">
      <text x={DIAG_PAD_L - 6} y={STRIP_BAR_Y + 10} textAnchor="end" fontSize="9" fill="var(--muted)">Misses</text>
      <rect
        x={DIAG_PAD_L} y={STRIP_BAR_Y} width={trackW} height={STRIP_BAR_H}
        rx="2" fill="var(--panel-alt)" stroke="var(--border-soft)" strokeWidth="0.8"
      />
      {strip.cells.map((c) => (
        <rect
          key={c.key} x={c.x} y={STRIP_BAR_Y + 0.5} width={c.width} height={STRIP_BAR_H - 1}
          fill="var(--err)" fillOpacity={c.opacity} data-strip-cell="1"
        >
          <title>{c.tooltip}</title>
        </rect>
      ))}
      {switches.map((sw) => (
        <line
          key={`sw-s-${sw.key}`} x1={sw.x} y1={STRIP_BAR_Y - 2} x2={sw.x} y2={STRIP_BAR_Y + STRIP_BAR_H + 2}
          stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="3 2"
        />
      ))}
    </svg>
  );
}

function PinballSvg({ model, title }: { readonly model: PinballChartModel; readonly title: string }): ReactElement {
  return (
    <svg
      className="forecast-svg"
      viewBox={`0 0 ${DIAG_W} ${PINBALL_H}`}
      role="img"
      aria-label={title}
      data-pinball-chart="1"
      data-pinball-mode={model.mode}
    >
      {model.yTicks.map((t, i) => (
        <g key={`py-${i}`}>
          <line
            x1={DIAG_PAD_L} y1={t.pos} x2={DIAG_W - DIAG_PAD_R} y2={t.pos}
            stroke="var(--border)" strokeWidth="0.7" strokeDasharray={i === 0 ? undefined : "2 3"}
          />
          <text x={DIAG_PAD_L - 6} y={t.pos + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">{t.label}</text>
        </g>
      ))}
      <line x1={DIAG_PAD_L} y1={PINBALL_PAD_T} x2={DIAG_PAD_L} y2={PINBALL_H - PINBALL_PAD_B} stroke="var(--border)" strokeWidth="1" />
      {model.mode === "cumulative" && model.excessAreaPath && (
        <path d={model.excessAreaPath} fill="var(--accent)" fillOpacity="0.24" stroke="var(--accent)" strokeWidth="1" />
      )}
      {model.mode === "cumulative" && model.shortfallAreaPath && (
        <path d={model.shortfallAreaPath} fill="var(--err)" fillOpacity="0.3" stroke="var(--err)" strokeWidth="1" />
      )}
      {model.mode === "cumulative" && model.totalLinePath && (
        <path d={model.totalLinePath} fill="none" stroke="var(--text)" strokeWidth="1.2" />
      )}
      {model.mode === "step" && model.bars.map((b) => (
        <g key={b.key}>
          {b.excessH > 0 && <rect x={b.x} y={b.excessY} width={b.width} height={b.excessH} fill="var(--accent)" fillOpacity="0.7" />}
          {b.shortfallH > 0 && <rect x={b.x} y={b.shortfallY} width={b.width} height={b.shortfallH} fill="var(--err)" fillOpacity="0.85" />}
          <title>{b.tooltip}</title>
        </g>
      ))}
      {model.baselinePath && (
        <path d={model.baselinePath} fill="none" stroke="var(--muted)" strokeWidth="1.3" strokeDasharray="3 3" data-pinball-baseline="1" />
      )}
      {model.switches.map((sw) => (
        <line
          key={`sw-p-${sw.key}`} x1={sw.x} y1={PINBALL_PAD_T} x2={sw.x} y2={PINBALL_H - PINBALL_PAD_B}
          stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="4 3"
        />
      ))}
      {model.xTicks.map((t, i) => (
        <text
          key={`px-${i}`} x={t.pos} y={PINBALL_H - 9}
          textAnchor={i === 0 ? "start" : i === model.xTicks.length - 1 ? "end" : "middle"}
          fontSize="9.5" fill="var(--muted)"
        >
          {t.label}
        </text>
      ))}
      <text x={DIAG_PAD_L - 6} y={PINBALL_PAD_T - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{model.unitLabel}</text>
    </svg>
  );
}

function PinballSummaryLine({ model, tau }: { readonly model: PinballChartModel; readonly tau: number }): ReactElement {
  const s = model.summary;
  const sfPct = s.shortfallSharePct === null ? "n/a" : `${s.shortfallSharePct.toFixed(1)}%`;
  const exPct = s.shortfallSharePct === null ? "n/a" : `${(100 - s.shortfallSharePct).toFixed(1)}%`;
  return (
    <p className="meta">
      Pinball (τ={tau}): <strong className="mono">{fmtKw(s.meanPinballKw)}</strong> · Shortfall{" "}
      <span className="mono">{fmtKw(s.meanShortfallPinballKw)}</span> ({sfPct}) · Excess{" "}
      <span className="mono">{fmtKw(s.meanExcessPinballKw)}</span> ({exPct})
      {s.baselineMeanPinballKw !== null && (
        <> · Persistence <span className="mono">{fmtKw(s.baselineMeanPinballKw)}</span></>
      )}
      {s.isEstimated && " · estimated from hourly buckets"}
    </p>
  );
}

export function PinballDiagnosticsStrip({
  strip,
  buildPinball,
  tau,
  stepLabel,
  titlePrefix,
  initialMode = "step",
}: {
  readonly strip: ExceedanceStripModel;
  readonly buildPinball: (mode: PinballDisplayMode) => PinballChartModel;
  readonly tau: number;
  readonly stepLabel: string;
  readonly titlePrefix: string;
  readonly initialMode?: PinballDisplayMode;
}): ReactElement {
  const [mode, setMode] = useState<PinballDisplayMode>(initialMode);
  const pinball = buildPinball(mode);
  const unitName = strip.isHourly ? "hrs" : "slots";

  return (
    <div className="diag-subpanel">
      <div className="diag-subhead">
        <span className="meta">
          <strong>Exceedance Strip (untruncated):</strong>{" "}
          <span className="mono">{strip.totalExceedances.toLocaleString("en-US")}</span>{" "}
          {strip.totalExceedances === 1 ? "miss" : "misses"} across{" "}
          <span className="mono">
            {strip.affectedBuckets.toLocaleString("en-US")}/{strip.totalBuckets.toLocaleString("en-US")}
          </span>{" "}
          {unitName}
        </span>
      </div>
      <div className="svg-scroll-wrap">
        <ExceedanceStripSvg
          strip={strip}
          switches={pinball.switches}
          title={`${titlePrefix} untruncated exceedance density strip`}
        />
      </div>
      {pinball.hasData && (
        <>
          <div className="diag-subhead diag-subhead--split">
            <PinballSummaryLine model={pinball} tau={tau} />
            <div className="segmented" role="group" aria-label="Pinball loss display mode">
              <button
                type="button"
                className={`seg-btn ${mode === "step" ? "seg-btn--active" : ""}`}
                aria-pressed={mode === "step"}
                onClick={() => setMode("step")}
              >
                {stepLabel}
              </button>
              <button
                type="button"
                className={`seg-btn ${mode === "cumulative" ? "seg-btn--active" : ""}`}
                aria-pressed={mode === "cumulative"}
                onClick={() => setMode("cumulative")}
              >
                Cumulative
              </button>
            </div>
          </div>
          <div className="chart-legend meta" style={{ marginBottom: "0.35rem" }}>
            <span className="legend-item">
              <span className="legend-swatch legend-swatch--err" />
              Shortfall Cost (τ · shortfall)
            </span>
            <span className="legend-item">
              <span className="legend-swatch legend-swatch--accent" />
              Excess Cost ((1−τ) · excess)
            </span>
            {pinball.baselinePath && (
              <span className="legend-item">
                <span className="legend-line legend-line--baseline" />
                Persistence Baseline
              </span>
            )}
          </div>
          <div className="svg-scroll-wrap">
            <PinballSvg model={pinball} title={`${titlePrefix} asymmetric pinball loss chart`} />
          </div>
        </>
      )}
    </div>
  );
}
