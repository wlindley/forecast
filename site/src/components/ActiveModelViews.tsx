import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso, normalizeTimeZone } from "../data/timeFormat";
import type {
  ActiveForecasterTimelineEntry,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ActiveModelWindowKey,
  ActiveModelWindowSummary,
  SectionStatus,
} from "../data/types";
import { StatusBadge } from "./StatusBadge";

const WINDOW_ORDER: readonly ActiveModelWindowKey[] = ["30d", "24h", "1h"];

const WINDOW_TITLES: Readonly<Record<ActiveModelWindowKey, string>> = {
  "1h": "Trailing 1 Hour",
  "24h": "Trailing 24 Hours",
  "30d": "Trailing 30 Days",
};

export function coverageTintClass(coveragePct: number | null): string {
  if (coveragePct === null) return "pill";
  if (coveragePct >= 99.9) return "pill pill--ok";
  if (coveragePct >= 99.0) return "pill pill--warn";
  return "pill pill--err";
}

function heroCoverageClass(coveragePct: number | null): string {
  if (coveragePct === null) return "window-hero-pct mono";
  if (coveragePct >= 99.9) return "window-hero-pct window-hero-pct--ok mono";
  if (coveragePct >= 99.0) return "window-hero-pct window-hero-pct--warn mono";
  return "window-hero-pct window-hero-pct--err mono";
}

function fmtNum(v: number | null, digits: number, suffix = ""): string {
  if (v === null) return "n/a";
  return `${v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}${suffix}`;
}

export function ActiveForecasterHeaderCard({
  title, status, data, active, timeZone, seriesSwitcher,
}: {
  readonly title: string;
  readonly status: SectionStatus;
  readonly data: ActiveModelPayload;
  readonly active: ActiveForecasterTimelineEntry;
  readonly timeZone?: string;
  readonly seriesSwitcher?: ReactElement;
}): ReactElement {
  const tz = normalizeTimeZone(timeZone);
  const horizonLabel = data.horizonSeconds % 3600 === 0
    ? `${data.horizonSeconds / 3600}h`
    : `${Math.round(data.horizonSeconds / 60)}m`;
  return (
    <section className="card card--compact">
      <div className="run-header-bar">
        <div className="run-header-main">
          <div className="run-title-row">
            <h2>{title}</h2>
            <StatusBadge status={status} />
            <span className="pill pill--accent mono" title={`Model: ${active.modelName} v${active.modelVersion}`}>
              {active.forecasterId}
            </span>
            <span className="pill">{horizonLabel}</span>
            <span className="pill">τ={data.objective.quantile}</span>
          </div>
          <p className="meta">
            As of <span title={formatUtcIso(data.asOfUtc)}>{formatLocalDateTime(data.asOfUtc, tz)}</span> · Timezone: {tz} · Switches: Sat/Sun (Pacific) · Pinball τ={data.objective.quantile} · {data.objective.ratioLabel} shortfall:excess
          </p>
        </div>
        {seriesSwitcher}
      </div>
    </section>
  );
}

function WindowKpiCard({ summary }: { readonly summary: ActiveModelWindowSummary }): ReactElement {
  return (
    <div className="window-card">
      <div className="kpi-label" style={{ marginBottom: "0.2rem" }}>{WINDOW_TITLES[summary.windowKey]}</div>
      <div className={heroCoverageClass(summary.coveragePct)}>{fmtNum(summary.coveragePct, 2, "%")}</div>
      <div className="meta" style={{ marginBottom: "0.55rem" }}>
        {summary.coveredSlots.toLocaleString("en-US")} / {summary.scoredSlots.toLocaleString("en-US")} slots covered
      </div>
      <div className="diag-list">
        <div className="diag-row">
          <span className="meta">Pinball</span>
          <span className="mono num" style={{ whiteSpace: "nowrap" }}>{fmtNum(summary.meanPinballKw, 3, " kW")} ({fmtNum(summary.normalizedPinballPct, 3, "%")})</span>
        </div>
        <div className="diag-row">
          <span className="meta">Mean Excess</span>
          <span className="mono num" style={{ whiteSpace: "nowrap" }}>{fmtNum(summary.meanExcessKw, 1, " kW")} ({fmtNum(summary.meanExcessPct, 2, "%")})</span>
        </div>
        <div className="diag-row">
          <span className="meta">Exceed. / Max</span>
          <span className="mono num" style={{ whiteSpace: "nowrap" }}>{summary.exceedanceCount.toLocaleString("en-US")} · {fmtNum(summary.maxShortfallKw, 1, " kW")}</span>
        </div>
        <div className="diag-row">
          <span className="meta">Abstain</span>
          <span className="mono num" style={{ whiteSpace: "nowrap" }}>{fmtNum(summary.abstentionRatePct, 2, "%")}</span>
        </div>
      </div>
    </div>
  );
}

export function TrailingWindowsCard({ series }: { readonly series: ActiveModelSeriesPayload }): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Trailing Objective &amp; Coverage Summary — {series.shortLabel}</h2>
        <span className="meta">Exact 5-minute scoring · 30d ref mean load: {fmtNum(series.referenceMeanActualKw, 1, " kW")}</span>
      </div>
      <div className="window-grid">
        {WINDOW_ORDER.map((key) => (
          <WindowKpiCard key={key} summary={series.windows[key]} />
        ))}
      </div>
    </section>
  );
}

export function TimelineAndExceedancesCards({
  timeline, series, timeZone,
}: {
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly series: ActiveModelSeriesPayload;
  readonly timeZone?: string;
}): ReactElement {
  const orderedTimeline = [...timeline].reverse();
  const worst = [...series.exceedances30d].sort((a, b) => b.shortfallKw - a.shortfallKw || b.tsUtc - a.tsUtc).slice(0, 10);
  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <h2>Active Forecaster Timeline</h2>
          <span className="meta">Sat/Sun transitions (Pacific)</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Effective</th><th>Forecaster</th><th>Model</th><th>Reason</th><th>Recorded</th></tr></thead>
            <tbody>
              {orderedTimeline.map((e) => (
                <tr key={`${e.effectiveFromUtc}-${e.forecasterId}`}>
                  <td className="mono" title={formatUtcIso(e.effectiveFromUtc)}>{formatLocalDateTime(e.effectiveFromUtc, timeZone)}</td>
                  <td className="mono">{e.forecasterId}</td>
                  <td>{e.modelName} v{e.modelVersion}</td>
                  <td className="summary-cell">{e.reason || "—"}</td>
                  <td className="mono" title={formatUtcIso(e.recordedAtUtc)}>{formatLocalDateTime(e.recordedAtUtc, timeZone)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="card">
        <div className="card-head">
          <h2>Worst 30d Exceedances — {series.shortLabel}</h2>
          <span className="meta">Top {worst.length} by shortfall</span>
        </div>
        {worst.length === 0 ? (
          <p className="meta">No exceedances recorded in the trailing 30 days.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Time</th><th className="num">Actual</th><th className="num">Forecast</th><th className="num">Shortfall</th><th>Active Forecaster</th></tr></thead>
              <tbody>
                {worst.map((e) => (
                  <tr key={`${e.tsUtc}-${e.shortfallKw}`}>
                    <td className="mono" title={formatUtcIso(e.tsUtc)}>{formatLocalDateTime(e.tsUtc, timeZone)}</td>
                    <td className="mono num">{fmtNum(e.actualKw, 1, " kW")}</td>
                    <td className="mono num">{fmtNum(e.forecastKw, 1, " kW")}</td>
                    <td className="mono num">{fmtNum(e.shortfallKw, 1, " kW")}</td>
                    <td className="mono">{e.forecasterId ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
