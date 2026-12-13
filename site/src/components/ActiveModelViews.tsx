/**
 * Header banner, trailing-window KPI score cards, timeline table, and worst
 * exceedances table for the Active Forecaster status page (`#/active_model`).
 *
 * User docs:
 *   Renders the current active forecaster summary, trailing 1h / 24h / 30d
 *   objective & coverage numbers (no separate score graphs), reverse-
 *   chronological Pacific weekend switch history, and top-10 worst 30d
 *   exceedances for the selected canonical load series.
 *
 * Maintainer docs:
 *   Depends on `./StatusBadge`, `../data/timeFormat`, and `../data/types`.
 *   Uses `:root` CSS custom properties exclusively.
 */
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

function fmtNum(v: number | null, digits: number, suffix = ""): string {
  return v === null ? "n/a" : `${v.toFixed(digits)}${suffix}`;
}

export function ActiveForecasterHeaderCard({
  title, status, data, active, timeZone,
}: {
  readonly title: string;
  readonly status: SectionStatus;
  readonly data: ActiveModelPayload;
  readonly active: ActiveForecasterTimelineEntry;
  readonly timeZone?: string;
}): ReactElement {
  const tz = normalizeTimeZone(timeZone);
  const horizonLabel = data.horizonSeconds % 3600 === 0
    ? `${data.horizonSeconds / 3600}h`
    : `${Math.round(data.horizonSeconds / 60)}m`;
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          <p className="meta">
            As of <span title={formatUtcIso(data.asOfUtc)}>{formatLocalDateTime(data.asOfUtc, tz)}</span> · Timezone: {tz}
          </p>
        </div>
        <StatusBadge status={status} />
      </div>
      <div className="pill-row">
        <span className="pill pill--accent mono">{active.forecasterId}</span>
        <span className="pill">Model: {active.modelName} v{active.modelVersion}</span>
        <span className="pill" title={formatUtcIso(active.effectiveFromUtc)}>
          Active since {formatLocalDateTime(active.effectiveFromUtc, tz)}
        </span>
        <span className="pill">Horizon: {horizonLabel}</span>
        <span className="pill">Target: ≥ {(data.targetQuantile * 100).toFixed(1)}% coverage</span>
        <span className="pill">Switches: Sat/Sun (Pacific)</span>
        <span className="pill">
          Pinball τ={data.objective.quantile} · {data.objective.ratioLabel} shortfall:excess · lower is better
        </span>
      </div>
    </section>
  );
}

function WindowKpiCard({ summary }: { readonly summary: ActiveModelWindowSummary }): ReactElement {
  return (
    <div className="window-card">
      <div className="card-head" style={{ marginBottom: "0.45rem" }}>
        <span className="kpi-label">{WINDOW_TITLES[summary.windowKey]}</span>
        <span className={coverageTintClass(summary.coveragePct)}>{fmtNum(summary.coveragePct, 2, "%")}</span>
      </div>
      <div className="meta" style={{ marginBottom: "0.55rem" }}>
        Coverage (forecast ≥ actual): {summary.coveredSlots.toLocaleString("en-US")} /{" "}
        {summary.scoredSlots.toLocaleString("en-US")} slots
      </div>
      <div className="diag-list">
        <div className="diag-row">
          <span className="meta">Objective (Pinball)</span>
          <span className="mono">{fmtNum(summary.meanPinballKw, 3, " kW")} ({fmtNum(summary.normalizedPinballPct, 3, "%")})</span>
        </div>
        <div className="diag-row">
          <span className="meta">Mean Excess</span>
          <span className="mono">{fmtNum(summary.meanExcessKw, 1, " kW")} ({fmtNum(summary.meanExcessPct, 2, "%")})</span>
        </div>
        <div className="diag-row">
          <span className="meta">Exceedances / Max Shortfall</span>
          <span className="mono">{summary.exceedanceCount.toLocaleString("en-US")} · {fmtNum(summary.maxShortfallKw, 1, " kW")}</span>
        </div>
        <div className="diag-row">
          <span className="meta">Abstention Rate</span>
          <span className="mono">{fmtNum(summary.abstentionRatePct, 2, "%")}</span>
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
        <WindowKpiCard summary={series.windows["1h"]} />
        <WindowKpiCard summary={series.windows["24h"]} />
        <WindowKpiCard summary={series.windows["30d"]} />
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
    <div className="split-grid">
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
              <thead><tr><th>Time</th><th>Actual</th><th>Forecast</th><th>Shortfall</th><th>Active Forecaster</th></tr></thead>
              <tbody>
                {worst.map((e) => (
                  <tr key={`${e.tsUtc}-${e.shortfallKw}`}>
                    <td className="mono" title={formatUtcIso(e.tsUtc)}>{formatLocalDateTime(e.tsUtc, timeZone)}</td>
                    <td className="mono">{e.actualKw.toFixed(1)} kW</td>
                    <td className="mono">{e.forecastKw.toFixed(1)} kW</td>
                    <td className="mono">{e.shortfallKw.toFixed(1)} kW</td>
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
