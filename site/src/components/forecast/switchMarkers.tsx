import type { ReactElement } from "react";
import { formatLocalDateTime } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";

export interface ChartSwitchMarker {
  readonly key: string;
  readonly x: number;
  readonly label: string;
  readonly tooltip: string;
  readonly kind?: "switch" | "promoted";
}

export interface SwitchMarkerLinesProps {
  readonly markers: readonly ChartSwitchMarker[];
  readonly topY: number;
  readonly bottomY: number;
  readonly rightX: number;
  readonly showLabels: boolean;
  readonly reservedTopIntervals?: readonly (readonly [number, number])[];
}

const CHAR_WIDTH_PX = 6.5;
const MIN_LABEL_WIDTH_PX = 48;
const LABEL_GAP_PX = 10;
const LABEL_ROW_STEP = 12;
const MAX_LABEL_LANES = 4;
const PROMOTED_MARKER_MIN_HORIZON_SEC = 7200;

interface PlacedLabel {
  readonly idx: number;
  readonly nearRight: boolean;
  readonly left: number;
  readonly right: number;
}

function interpolateTimestampX(ts: number, timestamps: readonly number[], padL: number, plotW: number): number {
  const last = timestamps.length - 1;
  if (ts <= timestamps[0]) return padL;
  if (ts >= timestamps[last]) return padL + plotW;
  for (let i = 0; i < last; i += 1) {
    if (ts <= timestamps[i + 1]) {
      const span = timestamps[i + 1] - timestamps[i];
      const frac = span > 0 ? (ts - timestamps[i]) / span : 0;
      return padL + ((i + frac) / last) * plotW;
    }
  }
  return padL + plotW;
}

function makeMarkersForEntry(
  entry: ActiveForecasterTimelineEntry,
  horizonSeconds: number,
  timestamps: readonly number[],
  padL: number,
  plotW: number,
  timeZone?: string,
): readonly ChartSwitchMarker[] {
  const startTs = timestamps[0];
  const endTs = timestamps[timestamps.length - 1];
  const switchTs = entry.effectiveFromUtc + horizonSeconds;
  const effText = formatLocalDateTime(entry.effectiveFromUtc, timeZone);
  const swText = formatLocalDateTime(switchTs, timeZone);
  const hasLag = horizonSeconds >= PROMOTED_MARKER_MIN_HORIZON_SEC;
  const out: ChartSwitchMarker[] = [];
  if (hasLag && entry.effectiveFromUtc >= startTs && entry.effectiveFromUtc <= endTs) {
    out.push({
      key: `${entry.effectiveFromUtc}-${entry.forecasterId}-promoted`,
      x: interpolateTimestampX(entry.effectiveFromUtc, timestamps, padL, plotW),
      label: `Promoted: ${entry.forecasterId}`,
      tooltip: `${entry.forecasterId} promoted at ${effText}; forecasts in effect at ${swText}`,
      kind: "promoted",
    });
  }
  if (switchTs >= startTs && switchTs <= endTs) {
    out.push({
      key: `${entry.effectiveFromUtc}-${entry.forecasterId}`,
      x: interpolateTimestampX(switchTs, timestamps, padL, plotW),
      label: hasLag ? `In effect: ${entry.forecasterId}` : entry.forecasterId,
      tooltip: `In effect: ${entry.forecasterId} at ${swText} (promoted ${effText})`,
      kind: "switch",
    });
  }
  return out;
}

export function buildSwitchMarkers(
  timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number,
  timestamps: readonly number[],
  padL: number,
  plotW: number,
  timeZone?: string,
): readonly ChartSwitchMarker[] {
  if (timestamps.length < 2 || timeline.length <= 1) return [];
  return timeline.slice(1).flatMap((entry) => makeMarkersForEntry(entry, horizonSeconds, timestamps, padL, plotW, timeZone));
}

function estimateLabelBox(mk: ChartSwitchMarker, idx: number, rightX: number): PlacedLabel {
  const width = Math.max(MIN_LABEL_WIDTH_PX, mk.label.length * CHAR_WIDTH_PX);
  const nearRight = mk.x + 4 + width > rightX;
  const left = nearRight ? mk.x - 4 - width : mk.x + 4;
  const right = nearRight ? mk.x - 4 : mk.x + 4 + width;
  return { idx, nearRight, left, right };
}

function overlapsLane(box: PlacedLabel, intervals: readonly (readonly [number, number])[]): boolean {
  return intervals.some(([l, r]) => box.left < r + LABEL_GAP_PX && box.right + LABEL_GAP_PX > l);
}

function computeLabelLayout(
  markers: readonly ChartSwitchMarker[],
  rightX: number,
  reservedTopIntervals?: readonly (readonly [number, number])[],
): readonly { readonly offset: number; readonly nearRight: boolean }[] {
  const boxes = markers.map((mk, idx) => estimateLabelBox(mk, idx, rightX)).sort((a, b) => a.left - b.left);
  const lanes: Array<Array<readonly [number, number]>> = reservedTopIntervals && reservedTopIntervals.length > 0
    ? [[...reservedTopIntervals]]
    : [];
  const layout = new Array<{ readonly offset: number; readonly nearRight: boolean }>(markers.length);
  for (const box of boxes) {
    let lane = lanes.findIndex((intervals) => !overlapsLane(box, intervals));
    if (lane === -1) {
      lane = lanes.length < MAX_LABEL_LANES ? lanes.length : lanes.length - 1;
      if (lane === lanes.length) lanes.push([]);
    }
    lanes[lane].push([box.left, box.right]);
    layout[box.idx] = { offset: lane * LABEL_ROW_STEP, nearRight: box.nearRight };
  }
  return layout;
}

export function SwitchMarkerLines({ markers, topY, bottomY, rightX, showLabels, reservedTopIntervals }: SwitchMarkerLinesProps): ReactElement | null {
  if (markers.length === 0) return null;
  const layout = showLabels ? computeLabelLayout(markers, rightX, reservedTopIntervals) : [];
  return (
    <>
      {markers.map((mk, idx) => {
        const placed = layout[idx];
        const nearRight = placed ? placed.nearRight : mk.x > rightX - MIN_LABEL_WIDTH_PX;
        const isPromoted = mk.kind === "promoted";
        const color = isPromoted ? "var(--muted)" : "var(--warn)";
        return (
          <g key={mk.key} data-switch-marker={mk.label} data-switch-kind={mk.kind ?? "switch"}>
            <line x1={mk.x} y1={topY} x2={mk.x} y2={bottomY} stroke={color} strokeWidth={isPromoted ? "1.1" : "1.3"} strokeDasharray={isPromoted ? "2 3" : "4 3"} strokeOpacity={isPromoted ? "0.85" : "1"} />
            {showLabels && placed && (
              <text x={nearRight ? mk.x - 4 : mk.x + 4} y={topY + 11 + placed.offset} textAnchor={nearRight ? "end" : "start"} fontSize="9.5" fontWeight={isPromoted ? "500" : "600"} fill={color}>
                {mk.label}
              </text>
            )}
            <title>{mk.tooltip}</title>
          </g>
        );
      })}
    </>
  );
}

export function SwitchMarkerLegend({ markers }: { readonly markers: readonly ChartSwitchMarker[] }): ReactElement | null {
  const hasPromoted = markers.some((m) => m.kind === "promoted");
  const hasSwitch = markers.some((m) => m.kind !== "promoted");
  if (!hasPromoted && !hasSwitch) return null;
  return (
    <>
      {hasPromoted && (
        <span className="fc-legend-item" title="When the model was promoted and began issuing forecasts">
          <span className="fc-legend-line fc-legend-line--promoted" />Model promoted
        </span>
      )}
      {hasSwitch && (
        <span className="fc-legend-item" title="When forecasts from the promoted model take effect on plotted timestamps">
          <span className="fc-legend-line fc-legend-line--switch" />Model in effect
        </span>
      )}
    </>
  );
}
