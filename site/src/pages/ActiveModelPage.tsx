/**
 * Active Forecaster dashboard page (`#/active_model`).
 *
 * User docs:
 *   Displays the currently active global Forecaster, canonical series switcher
 *   (`heatpump:fleet_total` / `nz_emi:total:NZ`), trailing 1h / 24h / 30d
 *   objective & coverage score cards, adaptive 30-day Forecast vs. Actual SVG
 *   chart, Pacific weekend switch timeline, and top-10 worst exceedances.
 *
 * Maintainer docs:
 *   Depends on `../components/{ActiveModelViews,ForecastVsActualChart,StatusBadge}`,
 *   `../data/{types,validators}`, and `./pageProps`. Degrades cleanly to a
 *   pending card before the first snapshot arrives or on schema mismatch.
 */
import { useState, type ReactElement } from "react";
import {
  ActiveForecasterHeaderCard,
  TimelineAndExceedancesCards,
  TrailingWindowsCard,
} from "../components/ActiveModelViews";
import { ForecastVsActualChart } from "../components/ForecastVsActualChart";
import { StatusBadge } from "../components/StatusBadge";
import type { ActiveModelPayload, ActiveModelSeriesPayload } from "../data/types";
import { parseActiveModelPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeActiveModelPayload(
  raw: Readonly<Record<string, unknown>> | undefined,
): ActiveModelPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseActiveModelPayload(raw);
  } catch {
    return null;
  }
}

function SeriesSwitcher({
  seriesList, selectedId, onSelect,
}: {
  readonly seriesList: readonly ActiveModelSeriesPayload[];
  readonly selectedId: string;
  readonly onSelect: (seriesId: string) => void;
}): ReactElement {
  return (
    <div className="segmented" role="group" aria-label="Canonical benchmark series">
      {seriesList.map((s) => {
        const cov = s.windows["30d"].coveragePct;
        const covLabel = cov === null ? "n/a" : `${cov.toFixed(2)}%`;
        const active = s.seriesId === selectedId;
        return (
          <button
            key={s.seriesId}
            type="button"
            className={`seg-btn ${active ? "seg-btn--active" : ""}`}
            aria-pressed={active}
            onClick={() => onSelect(s.seriesId)}
          >
            {s.label} <span className="mono">({covLabel} 30d)</span>
          </button>
        );
      })}
    </div>
  );
}

export function ActiveModelPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safeActiveModelPayload(snapshot?.payload);
  const [selectedSeriesId, setSelectedSeriesId] = useState<string | null>(null);

  if (!snapshot || !data || !data.activeForecaster || data.series.length === 0) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">
          {entry.summary || "Awaiting first Active Forecaster snapshot from agents-vm."}
        </p>
      </section>
    );
  }

  const activeSeries =
    data.series.find((s) => s.seriesId === selectedSeriesId) ?? data.series[0];

  return (
    <div className="stack">
      <ActiveForecasterHeaderCard
        title={entry.title}
        status={snapshot.status}
        data={data}
        active={data.activeForecaster}
        timeZone={timeZone}
      />
      <SeriesSwitcher
        seriesList={data.series}
        selectedId={activeSeries.seriesId}
        onSelect={setSelectedSeriesId}
      />
      <TrailingWindowsCard series={activeSeries} />
      <ForecastVsActualChart
        series={activeSeries}
        timeline={data.timeline}
        horizonSeconds={data.horizonSeconds}
        asOfUtc={data.asOfUtc}
        timeZone={timeZone}
      />
      <TimelineAndExceedancesCards timeline={data.timeline} series={activeSeries} timeZone={timeZone} />
    </div>
  );
}
