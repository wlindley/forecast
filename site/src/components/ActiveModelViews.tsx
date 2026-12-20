import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso, normalizeTimeZone } from "../data/timeFormat";
import type {
  ActiveForecasterTimelineEntry,
  ActiveModelBlendedWindow,
  ActiveModelHorizonSummary,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ActiveModelWindowKey,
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

export function formatHorizonSlugLabel(sec: number, slug?: string): string {
  if (slug) return slug;
  if (sec === 2_592_000) return "1m";
  if (sec === 604_800) return "1w";
  if (sec % 3600 === 0) return `${sec / 3600}h`;
  return `${Math.round(sec / 60)}m`;
}

export function ActiveHorizonSelector({
  horizons, selectedSlug, onSelect,
}: {
  readonly horizons: readonly ActiveModelHorizonSummary[];
  readonly selectedSlug: string;
  readonly onSelect: (h: ActiveModelHorizonSummary) => void;
}): ReactElement | null {
  if (horizons.length === 0) return null;
  return (
    <div className="horizon-grid horizon-grid--3" role="group" aria-label="Forecast horizon selector">
      {horizons.map((h) => {
        const active = h.slug === selectedSlug;
        return (
          <button
            key={h.slug} type="button"
            className={`horizon-card ${active ? "horizon-card--active" : ""}`}
            aria-pressed={active} data-horizon-card={h.slug}
            onClick={() => onSelect(h)}
          >
            <div className="horizon-card-top">
              <span className="horizon-card-title">{h.label}</span>
              <span className="pill pill--accent mono">{h.slug}</span>
              <StatusBadge status={h.status} />
            </div>
            <div className="horizon-card-model mono">{h.activeForecasterId ?? "Pending"}</div>
            <div className="horizon-card-metrics meta">
              <span>30d cov <strong className="mono">{fmtNum(h.coverage30dPct, 2, "%")}</strong></span>
              <span>wQL <strong className="mono">{fmtNum(h.normalizedPinball30dPct, 3, "%")}</strong></span>
            </div>
          </button>
        );
      })}
    </div>
  );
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
  const horizonLabel = formatHorizonSlugLabel(data.horizonSeconds, data.horizonSlug);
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
      </div>
    </section>
  );
}

function meanOpt(vals: readonly (number | null)[]): number | null {
  const valid = vals.filter((v): v is number => v !== null);
  return valid.length > 0 ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
}

function computeBlendedWindow(
  seriesList: readonly ActiveModelSeriesPayload[],
  key: ActiveModelWindowKey,
  precomputed?: Readonly<Record<ActiveModelWindowKey, ActiveModelBlendedWindow>>,
): ActiveModelBlendedWindow {
  const existing = precomputed?.[key];
  if (existing) return existing;
  const wins = seriesList.map((s) => s.windows[key]);
  const maxSfs = wins.map((w) => w.maxShortfallKw).filter((v): v is number => v !== null);
  return {
    windowKey: key, seriesCount: wins.length,
    coveragePct: meanOpt(wins.map((w) => w.coveragePct)),
    normalizedPinballPct: meanOpt(wins.map((w) => w.normalizedPinballPct)),
    meanPinballKw: meanOpt(wins.map((w) => w.meanPinballKw)),
    abstentionRatePct: meanOpt(wins.map((w) => w.abstentionRatePct)),
    exceedanceCount: wins.reduce((acc, w) => acc + w.exceedanceCount, 0),
    evaluatedSlots: wins.reduce((acc, w) => acc + w.evaluatedSlots, 0),
    scoredSlots: wins.reduce((acc, w) => acc + w.scoredSlots, 0),
    maxShortfallKw: maxSfs.length > 0 ? Math.max(...maxSfs) : null,
  };
}

function BlendedWindowKpiCard({
  summary, seriesList,
}: {
  readonly summary: ActiveModelBlendedWindow;
  readonly seriesList: readonly ActiveModelSeriesPayload[];
}): ReactElement {
  const meeting = seriesList.filter((s) => {
    const c = s.windows[summary.windowKey].coveragePct;
    return c !== null && c >= 99.9;
  }).length;
  return (
    <div className="window-card">
      <div className="kpi-label" style={{ marginBottom: "0.2rem" }}>{WINDOW_TITLES[summary.windowKey]}</div>
      <div className={heroCoverageClass(summary.coveragePct)}>{fmtNum(summary.coveragePct, 2, "%")}</div>
      <div className="meta" style={{ marginBottom: "0.55rem" }}>
        {meeting}/{seriesList.length} series ≥ 99.9% · {summary.scoredSlots.toLocaleString("en-US")} slots
      </div>
      <div className="diag-list">
        <div className="diag-row">
          <span className="meta">Blended wQL</span>
          <span className="mono num" style={{ whiteSpace: "nowrap" }}>{fmtNum(summary.normalizedPinballPct, 3, "%")} ({fmtNum(summary.meanPinballKw, 3, " kW")})</span>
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
  seriesList, blendedWindows,
}: {
  readonly seriesList: readonly ActiveModelSeriesPayload[];
  readonly blendedWindows?: Readonly<Record<ActiveModelWindowKey, ActiveModelBlendedWindow>>;
}): ReactElement {
  return (
    <section className="card" data-blended-rollup="1">
      <div className="card-head">
        <h2>Trailing Objective &amp; Coverage Summary — All Series Blend</h2>
        <span className="meta">Equal-weighted across {seriesList.length} canonical series · Exact 5-minute scoring</span>
      </div>
      <div className="window-grid">
        {WINDOW_ORDER.map((key) => (
          <BlendedWindowKpiCard key={key} summary={computeBlendedWindow(seriesList, key, blendedWindows)} seriesList={seriesList} />
        ))}
      </div>
      <details className="breakdown-details">
        <summary className="meta">Per-series trailing breakdown ({seriesList.length} series)</summary>
        <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
          <table>
            <thead>
              <tr>
                <th>Series</th><th className="num">30d Cov</th><th className="num">30d Pinball</th>
                <th className="num">30d wQL</th><th className="num">24h Cov</th><th className="num">1h Cov</th>
                <th className="num">30d Misses / Max</th>
              </tr>
            </thead>
            <tbody>
              {seriesList.map((s) => (
                <tr key={s.seriesId}>
                  <td>{s.label}</td>
                  <td className="mono num">{fmtNum(s.windows["30d"].coveragePct, 2, "%")}</td>
                  <td className="mono num">{fmtNum(s.windows["30d"].meanPinballKw, 3, " kW")}</td>
                  <td className="mono num">{fmtNum(s.windows["30d"].normalizedPinballPct, 3, "%")}</td>
                  <td className="mono num">{fmtNum(s.windows["24h"].coveragePct, 2, "%")}</td>
                  <td className="mono num">{fmtNum(s.windows["1h"].coveragePct, 2, "%")}</td>
                  <td className="mono num">{s.windows["30d"].exceedanceCount} · {fmtNum(s.windows["30d"].maxShortfallKw, 1, " kW")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function TimelineAndExceedancesCards({
  timeline, selectedSeries, timeZone,
}: {
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly selectedSeries: readonly ActiveModelSeriesPayload[];
  readonly timeZone?: string;
}): ReactElement {
  const orderedTimeline = [...timeline].reverse();
  const multi = selectedSeries.length > 1;
  const worst = selectedSeries
    .flatMap((s) => s.exceedances30d.map((e) => ({ ...e, seriesLabel: s.shortLabel })))
    .sort((a, b) => b.shortfallKw - a.shortfallKw || b.tsUtc - a.tsUtc)
    .slice(0, 10);
  const excTitle = multi
    ? `Worst 30d Exceedances — ${selectedSeries.length} Selected Series`
    : `Worst 30d Exceedances — ${selectedSeries[0]?.shortLabel ?? "Series"}`;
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
          <h2>{excTitle}</h2>
          <span className="meta">Top {worst.length} by shortfall</span>
        </div>
        {worst.length === 0 ? (
          <p className="meta">No exceedances recorded in the trailing 30 days.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>{multi && <th>Series</th>}<th className="num">Actual</th>
                  <th className="num">Forecast</th><th className="num">Shortfall</th><th>Active Forecaster</th>
                </tr>
              </thead>
              <tbody>
                {worst.map((e) => (
                  <tr key={`${e.seriesLabel}-${e.tsUtc}-${e.shortfallKw}`}>
                    <td className="mono" title={formatUtcIso(e.tsUtc)}>{formatLocalDateTime(e.tsUtc, timeZone)}</td>
                    {multi && <td>{e.seriesLabel}</td>}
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
