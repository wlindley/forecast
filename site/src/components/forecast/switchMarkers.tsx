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

const LABEL_COLLISION_PX = 80;
const LABEL_ROW_STEP = 11;
const MAX_LABEL_LANES = 3;
const RIGHT_FLIP_MARGIN_PX = 96;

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

function computeLabelRowOffsets(markers: readonly ChartSwitchMarker[]): readonly number[] {
  const ordered = markers.map((mk, idx) => ({ x: mk.x, idx })).sort((a, b) => a.x - b.x);
  const laneLastX: number[] = [];
  const offsets = new Array<number>(markers.length).fill(0);
  for (const item of ordered) {
    let lane = laneLastX.findIndex((lastX) => item.x - lastX >= LABEL_COLLISION_PX);
    if (lane === -1) {
      lane = laneLastX.length < MAX_LABEL_LANES
        ? laneLastX.length
        : laneLastX.indexOf(Math.min(...laneLastX));
    }
    laneLastX[lane] = item.x;
    offsets[item.idx] = lane * LABEL_ROW_STEP;
  }
  return offsets;
}

export function SwitchMarkerLines({ markers, topY, bottomY, rightX, showLabels }: SwitchMarkerLinesProps): ReactElement | null {
  if (markers.length === 0) return null;
  const offsets = showLabels ? computeLabelRowOffsets(markers) : [];
  return (
    <>
      {markers.map((mk, idx) => {
        const nearRight = mk.x > rightX - RIGHT_FLIP_MARGIN_PX;
        return (
          <g key={mk.key} data-switch-marker={mk.label}>
            <line x1={mk.x} y1={topY} x2={mk.x} y2={bottomY} stroke="var(--warn)" strokeWidth="1.2" strokeDasharray="4 3" />
            {showLabels && (
              <text x={nearRight ? mk.x - 4 : mk.x + 4} y={topY + 11 + offsets[idx]} textAnchor={nearRight ? "end" : "start"} fontSize="9.5" fontWeight="600" fill="var(--warn)">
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
