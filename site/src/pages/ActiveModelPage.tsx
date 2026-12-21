import { useEffect, useState, type ReactElement } from "react";
import {
  ActiveForecasterHeaderCard,
  ActiveHorizonSelector,
  TimelineAndExceedancesCards,
  TrailingWindowsCard,
  formatHorizonSlugLabel,
} from "../components/ActiveModelViews";
import { ForecastVsActualChart } from "../components/ForecastVsActualChart";
import { StatusBadge } from "../components/StatusBadge";
import type { ActiveModelHorizonSummary, ActiveModelPayload, ActiveModelSeriesPayload } from "../data/types";
import { parseActiveModelPayload, parseActiveModelTraceShard } from "../data/validators";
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

function hydrateSeries(
  series: ActiveModelSeriesPayload,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>> | undefined,
): ActiveModelSeriesPayload {
  if (!series.tracePath) return series;
  const raw = traces?.[series.tracePath];
  if (!raw) return series;
  try {
    const shard = parseActiveModelTraceShard(raw);
    return {
      ...series,
      bucketSeconds: shard.bucketSeconds ?? series.bucketSeconds,
      detail24h: shard.detail24h,
      hourly30d: shard.hourly30d,
      exceedances30d: shard.exceedances30d,
      totalExceedances30d: shard.totalExceedances30d,
      exceedancesTruncated: shard.exceedancesTruncated,
      ...(shard.forwardOutlook !== undefined ? { forwardOutlook: shard.forwardOutlook } : {}),
    };
  } catch {
    return series;
  }
}

export function ActiveModelPage({
  entry, snapshot, timeZone, sections, onLoadCompanion, traces, onLoadTrace,
}: PageProps): ReactElement {
  const primaryData = safeActiveModelPayload(snapshot?.payload);
  const horizons = primaryData?.horizons ?? [];
  const primarySlug = primaryData ? formatHorizonSlugLabel(primaryData.horizonSeconds, primaryData.horizonSlug) : "1h";
  const [selectedHorizonSlug, setSelectedHorizonSlug] = useState<string | null>(null);
  const [selectedSeriesIds, setSelectedSeriesIds] = useState<readonly string[] | null>(null);

  const activeSlug = selectedHorizonSlug ?? primarySlug;
  const activeHorizonMeta = horizons.find((h) => h.slug === activeSlug) ?? null;
  const activeSnap = activeHorizonMeta && activeSlug !== primarySlug
    ? (sections?.[activeHorizonMeta.sectionId] ?? null)
    : snapshot;
  const data = safeActiveModelPayload(activeSnap?.payload) ?? (activeSlug === primarySlug ? primaryData : null);

  const validIds = new Set((data?.series ?? []).map((s) => s.seriesId));
  const filteredSelected = (selectedSeriesIds ?? []).filter((id) => validIds.has(id));
  const effectiveSelectedIds = filteredSelected.length > 0
    ? filteredSelected
    : (data && data.series.length > 0 ? [data.series[0].seriesId] : []);
  const pendingTracePaths = (data?.series ?? [])
    .filter((s) => effectiveSelectedIds.includes(s.seriesId) && Boolean(s.tracePath) && !traces?.[s.tracePath!])
    .map((s) => s.tracePath!);
  const pendingTraceKey = pendingTracePaths.join("|");

  useEffect(() => {
    if (!onLoadTrace || !pendingTraceKey) return;
    for (const tp of pendingTraceKey.split("|")) onLoadTrace(tp);
  }, [onLoadTrace, pendingTraceKey]);

  const handleSelectHorizon = (h: ActiveModelHorizonSummary): void => {
    setSelectedHorizonSlug(h.slug);
    if (h.slug !== primarySlug) onLoadCompanion?.(h.sectionId, h.dataPath);
  };

  if (!snapshot || !primaryData || (!data && activeSlug === primarySlug)) {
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

  if (!data || !data.activeForecaster || data.series.length === 0) {
    return (
      <div className="stack">
        <ActiveHorizonSelector horizons={horizons} selectedSlug={activeSlug} onSelect={handleSelectHorizon} />
        <section className="card">
          <div className="card-head">
            <h2>{entry.title} ({activeSlug})</h2>
            <StatusBadge status={activeHorizonMeta?.status ?? entry.status} />
          </div>
          <p className="meta">
            {activeHorizonMeta && !activeSnap
              ? `Loading ${activeHorizonMeta.label} snapshot…`
              : (activeHorizonMeta?.summary || entry.summary || "Awaiting first Active Forecaster snapshot from agents-vm.")}
          </p>
        </section>
      </div>
    );
  }

  const hydratedAllSeries = data.series.map((s) => hydrateSeries(s, traces));
  const selectedSeriesList = hydratedAllSeries.filter((s) => effectiveSelectedIds.includes(s.seriesId));
  const primarySeries = selectedSeriesList[0] ?? hydratedAllSeries[0];

  const handleToggleSeries = (seriesId: string): void => {
    setSelectedSeriesIds((prev) => {
      const cur = (prev ?? [data.series[0].seriesId]).filter((id) => validIds.has(id));
      const base = cur.length > 0 ? cur : [data.series[0].seriesId];
      if (base.includes(seriesId)) return base.length > 1 ? base.filter((id) => id !== seriesId) : base;
      return [...base, seriesId];
    });
  };
  const handleSoloSeries = (seriesId: string): void => setSelectedSeriesIds([seriesId]);
  const handleSelectAllSeries = (): void => setSelectedSeriesIds(data.series.map((s) => s.seriesId));

  return (
    <div className="stack">
      <ActiveHorizonSelector horizons={horizons} selectedSlug={activeSlug} onSelect={handleSelectHorizon} />
      <ActiveForecasterHeaderCard
        title={entry.title}
        status={activeSnap?.status ?? snapshot.status}
        data={data}
        active={data.activeForecaster}
        timeZone={timeZone}
      />
      <TrailingWindowsCard seriesList={hydratedAllSeries} blendedWindows={data.blendedWindows} />
      <ForecastVsActualChart
        series={primarySeries}
        allSeries={hydratedAllSeries}
        selectedSeriesIds={effectiveSelectedIds}
        onToggleSeries={handleToggleSeries}
        onSoloSeries={handleSoloSeries}
        onSelectAllSeries={handleSelectAllSeries}
        timeline={data.timeline}
        horizonSeconds={data.horizonSeconds}
        targetQuantile={data.targetQuantile}
        asOfUtc={data.asOfUtc}
        timeZone={timeZone}
        loadingTraces={pendingTracePaths.length > 0}
      />
      <TimelineAndExceedancesCards timeline={data.timeline} selectedSeries={selectedSeriesList} timeZone={timeZone} />
    </div>
  );
}
