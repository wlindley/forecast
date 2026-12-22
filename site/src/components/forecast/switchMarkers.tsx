import type { ReactElement } from "react";
import { formatLocalDateTime } from "../../data/timeFormat";
import type { ActiveForecasterTimelineEntry } from "../../data/types";

export interface ChartSwitchMarker {
  readonly key: string;
  readonly x: number;
  readonly label: string;
  readonly tooltip: string;
}

export interface SwitchMarkerLinesProps {
  readonly markers: readonly ChartSwitchMarker[];
  readonly topY: number;
  readonly bottomY: number;
  readonly rightX: number;
  readonly showLabels: boolean;
}

const CHAR_WIDTH_PX = 6.5;
const MIN_LABEL_WIDTH_PX = 48;
const LABEL_GAP_PX = 10;
const LABEL_ROW_STEP = 12;
const MAX_LABEL_LANES = 4;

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

export function buildSwitchMarkers(
  timeline: readonly ActiveForecasterTimelineEntry[],
  horizonSeconds: number,
  timestamps: readonly number[],
  padL: number,
  plotW: number,
  timeZone?: string,
): readonly ChartSwitchMarker[] {
  if (timestamps.length < 2 || timeline.length <= 1) return [];
  const startTs = timestamps[0];
  const endTs = timestamps[timestamps.length - 1];
  return timeline
    .slice(1)
    .map((entry) => ({ entry, switchTs: entry.effectiveFromUtc + horizonSeconds }))
    .filter(({ switchTs }) => switchTs >= startTs && switchTs <= endTs)
    .map(({ entry, switchTs }) => ({
      key: `${entry.effectiveFromUtc}-${entry.forecasterId}`,
      x: interpolateTimestampX(switchTs, timestamps, padL, plotW),
      label: entry.forecasterId,
      tooltip: `Switch to ${entry.forecasterId} at ${formatLocalDateTime(switchTs, timeZone)} (effective ${formatLocalDateTime(entry.effectiveFromUtc, timeZone)})`,
    }));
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
): readonly { readonly offset: number; readonly nearRight: boolean }[] {
  const boxes = markers.map((mk, idx) => estimateLabelBox(mk, idx, rightX)).sort((a, b) => a.left - b.left);
  const lanes: Array<Array<readonly [number, number]>> = [];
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

export function SwitchMarkerLines({ markers, topY, bottomY, rightX, showLabels }: SwitchMarkerLinesProps): ReactElement | null {
  if (markers.length === 0) return null;
  const layout = showLabels ? computeLabelLayout(markers, rightX) : [];
  return (
    <>
      {markers.map((mk, idx) => {
        const placed = layout[idx];
        const nearRight = placed ? placed.nearRight : mk.x > rightX - MIN_LABEL_WIDTH_PX;
        return (
          <g key={mk.key} data-switch-marker={mk.label}>
            <line x1={mk.x} y1={topY} x2={mk.x} y2={bottomY} stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="4 3" />
            {showLabels && placed && (
              <text x={nearRight ? mk.x - 4 : mk.x + 4} y={topY + 11 + placed.offset} textAnchor={nearRight ? "end" : "start"} fontSize="9.5" fontWeight="600" fill="var(--warn)">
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
