import { useState, type ReactElement } from "react";
import { normalizeTimeZone, type AxisWindow } from "../data/timeFormat";
import type { ActiveForecasterTimelineEntry, ActiveModelSeriesPayload } from "../data/types";
import { buildActiveOverlayChartModel, buildChartModel } from "./forecastChartModel";
import { ChartLegend, ForecastSvg, OverlayForecastSvg, SeriesTogglePanel } from "./ForecastChartParts";
import { seriesColorForIndex } from "./modelsTraceModel";
import {
  buildCombinedWqlModel, buildDetailExceedanceStrip, buildDetailPinballModel,
  buildHourlyExceedanceStrip, buildHourlyPinballModel, buildOverlayExceedanceStrips,
  type CombinedWqlSeriesInput, type PinballDisplayMode, type PinballSwitchInput,
} from "./pinballDiagnostics";
import { AlignedChartsScroll, OverlayPinballDiagnosticsStrip, PinballDiagnosticsStrip } from "./PinballDiagnosticsStrip";

export interface ForecastVsActualChartProps {
  readonly series: ActiveModelSeriesPayload;
  readonly allSeries?: readonly ActiveModelSeriesPayload[];
  readonly selectedSeriesIds?: readonly string[];
  readonly onToggleSeries?: (seriesId: string) => void;
  readonly onSoloSeries?: (seriesId: string) => void;
  readonly onSelectAllSeries?: () => void;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly horizonSeconds: number;
  readonly asOfUtc: number;
  readonly targetQuantile?: number;
  readonly initialWindow?: AxisWindow;
  readonly initialShowForward?: boolean;
  readonly timeZone?: string;
  readonly loadingTraces?: boolean;
}

const CHART_WINDOWS: readonly AxisWindow[] = ["24h", "7d", "30d"];
const WINDOW_SECS: Readonly<Record<AxisWindow, number>> = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400 };

function formatHorizonBadge(sec: number): string {
  if (sec % 86400 === 0) {
    const days = sec / 86400;
    if (days === 30) return "1m";
    if (days === 7) return "1w";
    return `${days}d`;
  }
  return sec % 3600 === 0 ? `${sec / 3600}h` : `${Math.round(sec / 60)}m`;
}

function hasAnyForward(list: readonly ActiveModelSeriesPayload[]): boolean {
  return list.some((s) => Boolean(s.forwardOutlook && (s.forwardOutlook.points.length > 0 || s.forwardOutlook.buckets.length > 0)));
}

export function ForecastVsActualChart({
  series, allSeries, selectedSeriesIds, onToggleSeries, onSoloSeries, onSelectAllSeries,
  timeline, horizonSeconds, asOfUtc, targetQuantile = 0.999, initialWindow = "30d", initialShowForward, timeZone, loadingTraces = false,
}: ForecastVsActualChartProps): ReactElement {
  const [window, setWindow] = useState<AxisWindow>(initialWindow);
  const activeSeriesList = allSeries && selectedSeriesIds && selectedSeriesIds.length > 0
    ? allSeries.filter((s) => selectedSeriesIds.includes(s.seriesId))
    : [series];
  const effectiveSeries = activeSeriesList.length > 0 ? activeSeriesList : [series];
  const forwardAvailable = hasAnyForward(effectiveSeries);
  const [showForward, setShowForward] = useState<boolean>(initialShowForward ?? forwardAvailable);
  const tz = normalizeTimeZone(timeZone);
  const startUtc = asOfUtc - WINDOW_SECS[window];
  const useForward = showForward && forwardAvailable;
  const isOverlay = effectiveSeries.length > 1;
  const allSeriesIds = (allSeries ?? [series]).map((s) => s.seriesId);
  const singleModel = isOverlay ? null : buildChartModel(effectiveSeries[0], timeline, horizonSeconds, asOfUtc, window, tz, useForward);
  const overlayModel = isOverlay ? buildActiveOverlayChartModel(effectiveSeries, allSeriesIds, timeline, horizonSeconds, asOfUtc, window, tz, useForward) : null;
  const endUtc = singleModel ? singleModel.endUtc : (overlayModel?.endUtc ?? asOfUtc);
  const hasData = singleModel ? singleModel.hasData : Boolean(overlayModel?.hasData);
  const hasSwitches = singleModel ? singleModel.switches.length > 0 : Boolean(overlayModel && overlayModel.switches.length > 0);
  const switchInputs: readonly PinballSwitchInput[] = timeline.slice(1).map((entry) => ({
    key: `${entry.effectiveFromUtc}-${entry.forecasterId}`, tsUtc: entry.effectiveFromUtc + horizonSeconds, label: entry.forecasterId,
  }));
  const primary = effectiveSeries[0];
  const useSingleDetail = window === "24h" && primary.detail24h.length > 0;
  const bucketSec = primary.bucketSeconds ?? 3600;
  const singleStrip = !isOverlay
    ? (useSingleDetail
      ? buildDetailExceedanceStrip(primary.detail24h, startUtc, endUtc, tz)
      : buildHourlyExceedanceStrip(primary.hourly30d.filter((b) => b.bucketStartUtc + bucketSec >= startUtc && b.bucketStartUtc <= asOfUtc), startUtc, endUtc, tz))
    : null;
  const buildSinglePinball = (mode: PinballDisplayMode) => (
    useSingleDetail
      ? buildDetailPinballModel(primary.detail24h, targetQuantile, startUtc, endUtc, mode, switchInputs, tz)
      : buildHourlyPinballModel(primary.hourly30d, primary.exceedances30d, targetQuantile, startUtc, endUtc, mode, switchInputs, tz)
  );
  const overlayInputs: readonly CombinedWqlSeriesInput[] = isOverlay
    ? effectiveSeries.map((s) => ({
      seriesId: s.seriesId, shortLabel: s.shortLabel, color: seriesColorForIndex(Math.max(0, allSeriesIds.indexOf(s.seriesId))),
      detailPoints: s.detail24h, hourlyBuckets: s.hourly30d, exceedances: s.exceedances30d,
    }))
    : [];
  const viewMode = window === "24h" && effectiveSeries.some((s) => s.detail24h.length > 0) ? "detail" : "hourly";
  const showSidePanel = Boolean(allSeries && allSeries.length > 1 && onToggleSeries);
  const titleText = isOverlay ? `Forecast vs. Actual — ${effectiveSeries.length} Series Overlay` : `Forecast vs. Actual — ${primary.label}`;

  const chartBody = (
    <div className="chart-main-col">
      <ChartLegend window={window} hasSwitches={hasSwitches} hasForward={useForward} overlayCurves={overlayModel?.curves} />
      {!hasData ? (
        <p className="meta">{loadingTraces ? "Loading series trace data…" : "No forecast or actual points in this window yet."}</p>
      ) : (
        <AlignedChartsScroll>
          {singleModel && <ForecastSvg model={singleModel} title={`${primary.label} ${window} forecast vs actual chart`} />}
          {overlayModel && <OverlayForecastSvg model={overlayModel} title={`${effectiveSeries.length} series ${window} overlay chart`} />}
          {singleStrip && (
            <PinballDiagnosticsStrip
              strip={singleStrip} buildPinball={buildSinglePinball} tau={targetQuantile}
              stepLabel={useSingleDetail ? "Per-5m" : (bucketSec === 3600 ? "Hourly" : `${Math.round(bucketSec / 3600)}h`)} titlePrefix={`${primary.label} ${window}`}
            />
          )}
          {isOverlay && (
            <OverlayPinballDiagnosticsStrip
              strips={buildOverlayExceedanceStrips(overlayInputs, viewMode, startUtc, endUtc, tz)}
              buildCombinedWql={(mode) => buildCombinedWqlModel(overlayInputs, viewMode, targetQuantile, startUtc, endUtc, mode, tz)}
              tau={targetQuantile} stepLabel={viewMode === "detail" ? "Per-5m" : (bucketSec === 3600 ? "Hourly" : `${Math.round(bucketSec / 3600)}h`)} titlePrefix={`Overlay ${window}`}
            />
          )}
        </AlignedChartsScroll>
      )}
    </div>
  );

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{titleText}</h2>
          <p className="meta">Stitched by forecast origin time · Axis in local time ({tz})</p>
        </div>
        <div className="chart-head-controls">
          {forwardAvailable && (
            <button
              type="button" className={`seg-btn ${useForward ? "seg-btn--active" : ""}`}
              aria-pressed={useForward} onClick={() => setShowForward((v) => !v)}
            >
              +{formatHorizonBadge(horizonSeconds)} Outlook
            </button>
          )}
          <div className="segmented" role="group" aria-label="Chart time window">
            {CHART_WINDOWS.map((w) => (
              <button
                key={w} type="button" className={`seg-btn ${window === w ? "seg-btn--active" : ""}`}
                aria-pressed={window === w} onClick={() => setWindow(w)}
              >
                {w}
              </button>
            ))}
          </div>
        </div>
      </div>
      {showSidePanel && allSeries ? (
        <div className="chart-with-series-panel">
          {chartBody}
          <SeriesTogglePanel
            allSeries={allSeries} selectedIds={new Set(effectiveSeries.map((s) => s.seriesId))}
            onToggle={onToggleSeries} onSolo={onSoloSeries} onSelectAll={onSelectAllSeries}
          />
        </div>
      ) : chartBody}
    </section>
  );
}
