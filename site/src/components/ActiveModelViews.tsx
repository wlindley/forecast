import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso, normalizeTimeZone } from "../data/timeFormat";
import type {
  ActiveForecasterTimelineEntry,
  ActiveModelObjectiveTransition,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ActiveModelWindowKey,
  ActiveModelWindowSummary,
  SectionStatus,
} from "../data/types";
import { coverageTintClass, coverageTone } from "./coverageTone";
import { StatusBadge } from "./StatusBadge";

export { coverageTintClass };

const WINDOW_ORDER: readonly ActiveModelWindowKey[] = ["30d", "24h", "1h"];

const WINDOW_TITLES: Readonly<Record<ActiveModelWindowKey, string>> = {
  "1h": "Trailing 1 Hour",
  "24h": "Trailing 24 Hours",
  "30d": "Trailing 30 Days",
};

function heroCoverageClass(coveragePct: number | null, targetQuantile = 0.99): string {
  const tone = coverageTone(coveragePct, targetQuantile);
  return tone === null ? "window-hero-pct mono" : `window-hero-pct window-hero-pct--${tone} mono`;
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

function WindowKpiCard({
  summary, targetQuantile,
}: {
  readonly summary: ActiveModelWindowSummary;
  readonly targetQuantile: number;
}): ReactElement {
  return (
    <div className="window-card">
      <div className="kpi-label" style={{ marginBottom: "0.2rem" }}>{WINDOW_TITLES[summary.windowKey]}</div>
      <div className={heroCoverageClass(summary.coveragePct, targetQuantile)}>{fmtNum(summary.coveragePct, 2, "%")}</div>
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

export function TrailingWindowsCard({
  series, targetQuantile = 0.99, objectiveTransitions = [], timeZone,
}: {
  readonly series: ActiveModelSeriesPayload;
  readonly targetQuantile?: number;
  readonly objectiveTransitions?: readonly ActiveModelObjectiveTransition[];
  readonly timeZone?: string;
}): ReactElement {
  const latestTransition = objectiveTransitions.length > 0
    ? objectiveTransitions[objectiveTransitions.length - 1]
    : null;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Trailing Objective &amp; Coverage Summary — {series.shortLabel}</h2>
        <span className="meta">Exact 5-minute scoring · 30d ref mean load: {fmtNum(series.referenceMeanActualKw, 1, " kW")}</span>
      </div>
      {latestTransition !== null && (
        <p className="meta" data-objective-note="1" style={{ marginBottom: "0.75rem" }}>
          <span className="pill pill--accent" style={{ marginRight: "0.5rem" }}>Objective Change</span>
          τ={latestTransition.fromQuantile} ({latestTransition.fromRatioLabel}) → τ={latestTransition.toQuantile} ({latestTransition.toRatioLabel}) at{" "}
          <span className="mono" title={formatUtcIso(latestTransition.tsUtc)}>
            {formatLocalDateTime(latestTransition.tsUtc, timeZone)}
          </span>
          {" "}· Earlier forecasts stay scored at their issued quantile.
        </p>
      )}
      <div className="window-grid">
        {WINDOW_ORDER.map((key) => (
          <WindowKpiCard key={key} summary={series.windows[key]} targetQuantile={targetQuantile} />
        ))}
      </div>
    </section>
  );
}

type TimelineRowItem =
  | { readonly kind: "forecaster"; readonly tsUtc: number; readonly entry: ActiveForecasterTimelineEntry }
  | { readonly kind: "objective"; readonly tsUtc: number; readonly transition: ActiveModelObjectiveTransition };

function buildMergedTimelineRows(
  timeline: readonly ActiveForecasterTimelineEntry[],
  objectiveTransitions: readonly ActiveModelObjectiveTransition[],
): readonly TimelineRowItem[] {
  const rows: TimelineRowItem[] = [
    ...timeline.map((entry) => ({ kind: "forecaster" as const, tsUtc: entry.effectiveFromUtc, entry })),
    ...objectiveTransitions.map((transition) => ({ kind: "objective" as const, tsUtc: transition.tsUtc, transition })),
  ];
  return rows.sort((a, b) => b.tsUtc - a.tsUtc || (a.kind === "objective" ? -1 : 1));
}

export function TimelineAndExceedancesCards({
  timeline, series, objectiveTransitions = [], timeZone,
}: {
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly series: ActiveModelSeriesPayload;
  readonly objectiveTransitions?: readonly ActiveModelObjectiveTransition[];
  readonly timeZone?: string;
}): ReactElement {
  const orderedRows = buildMergedTimelineRows(timeline, objectiveTransitions);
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
              {orderedRows.map((item) => (
                item.kind === "forecaster" ? (
                  <tr key={`${item.entry.effectiveFromUtc}-${item.entry.forecasterId}`}>
                    <td className="mono" title={formatUtcIso(item.entry.effectiveFromUtc)}>{formatLocalDateTime(item.entry.effectiveFromUtc, timeZone)}</td>
                    <td className="mono">{item.entry.forecasterId}</td>
                    <td>{item.entry.modelName} v{item.entry.modelVersion}</td>
                    <td className="summary-cell">{item.entry.reason || "—"}</td>
                    <td className="mono" title={formatUtcIso(item.entry.recordedAtUtc)}>{formatLocalDateTime(item.entry.recordedAtUtc, timeZone)}</td>
                  </tr>
                ) : (
                  <tr key={`obj-${item.transition.tsUtc}-${item.transition.toQuantile}`} data-objective-timeline-row="1">
                    <td className="mono" title={formatUtcIso(item.transition.tsUtc)}>{formatLocalDateTime(item.transition.tsUtc, timeZone)}</td>
                    <td><span className="pill pill--accent">Objective</span></td>
                    <td className="mono">τ={item.transition.fromQuantile} → τ={item.transition.toQuantile}</td>
                    <td className="summary-cell">Pinball ratio {item.transition.fromRatioLabel} → {item.transition.toRatioLabel}</td>
                    <td className="mono">—</td>
                  </tr>
                )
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
