/**
 * Zero-dependency SVG step/trend chart with tool/config version change markers.
 *
 * User docs:
 *   Renders compact time-series charts over `HistoryPoint[]` for allowlist
 *   size, `>30 SLOC` tail count, and structural violations. Draws vertical
 *   dashed markers whenever `toolVersionTag` transitions between points so
 *   ruler or tool bumps never masquerade as code-quality regressions.
 *
 * Maintainer docs:
 *   Depends only on `../data/{timeFormat,types}`. Uses `:root` CSS custom
 *   properties exclusively (zero raw color literals).
 */
import type { ReactElement } from "react";
import { formatLocalIsoDate } from "../data/timeFormat";
import type { HistoryPoint } from "../data/types";

export interface TrendSeriesProps {
  readonly title: string;
  readonly unit?: string;
  readonly history: readonly HistoryPoint[];
  readonly valueOf: (metrics: Readonly<Record<string, unknown>>) => number | null;
  readonly versionKey?: string;
  readonly yMin?: number;
  readonly yMax?: number;
  readonly formatLatest?: (val: number) => string;
  readonly timeZone?: string;
}

interface PlotPoint {
  readonly x: number;
  readonly y: number;
  readonly value: number;
  readonly versionTag: string;
  readonly label: string;
}

const W = 320;
const H = 110;
const PAD_L = 30;
const PAD_R = 10;
const PAD_T = 16;
const PAD_B = 22;

function toPlotPoints(
  history: readonly HistoryPoint[],
  valueOf: (m: Readonly<Record<string, unknown>>) => number | null,
  versionKey: string,
  yMin: number,
  yMaxOverride?: number,
  timeZone?: string,
): { readonly points: readonly PlotPoint[]; readonly minY: number; readonly maxY: number } {
  const raw = history
    .map((pt) => ({ pt, val: valueOf(pt.metrics) }))
    .filter((row): row is { readonly pt: HistoryPoint; readonly val: number } => row.val !== null);
  if (raw.length === 0) return { points: [], minY: yMin, maxY: yMaxOverride ?? Math.max(1, yMin + 1) };
  const maxY = yMaxOverride ?? Math.max(yMin + 1, ...raw.map((r) => r.val));
  const spanY = Math.max(1e-6, maxY - yMin);
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const points = raw.map((row, idx) => {
    const x = raw.length === 1 ? PAD_L + plotW / 2 : PAD_L + (idx / (raw.length - 1)) * plotW;
    const norm = Math.max(0, Math.min(1, (row.val - yMin) / spanY));
    const y = PAD_T + plotH - norm * plotH;
    return {
      x, y, value: row.val,
      versionTag: String(row.pt.metrics[versionKey] ?? ""),
      label: formatLocalIsoDate(row.pt.timestamp, timeZone),
    };
  });
  return { points, minY: yMin, maxY };
}

function buildStepPath(points: readonly PlotPoint[]): string {
  if (points.length === 0) return "";
  return points
    .map((pt, i) => (i === 0 ? `M ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}` : `H ${pt.x.toFixed(1)} V ${pt.y.toFixed(1)}`))
    .join(" ");
}

export function QualityTrendChart({
  title, unit = "", history, valueOf, versionKey = "toolVersionTag", yMin = 0, yMax, formatLatest, timeZone,
}: TrendSeriesProps): ReactElement {
  const { points, minY, maxY } = toPlotPoints(history, valueOf, versionKey, yMin, yMax, timeZone);
  const latest = points[points.length - 1];
  const latestText = latest ? (formatLatest ? formatLatest(latest.value) : `${latest.value}${unit}`) : "—";
  const versionMarkers = points.filter(
    (pt, idx) => idx > 0 && pt.versionTag !== "" && pt.versionTag !== points[idx - 1]?.versionTag,
  );
  return (
    <div className="trend-card">
      <div className="trend-head">
        <span className="kpi-label">{title}</span>
        <span className="mono">{latestText}</span>
      </div>
      {points.length === 0 ? (
        <p className="meta">Awaiting history points.</p>
      ) : (
        <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} trend chart`}>
          <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <text x={PAD_L - 4} y={PAD_T + 4} textAnchor="end" fontSize="9" fill="var(--muted)">{maxY}</text>
          <text x={PAD_L - 4} y={H - PAD_B + 3} textAnchor="end" fontSize="9" fill="var(--muted)">{minY}</text>
          {versionMarkers.map((mk) => (
            <g key={`ver-${mk.x}-${mk.versionTag}`} data-version-marker={mk.versionTag}>
              <line x1={mk.x} y1={PAD_T} x2={mk.x} y2={H - PAD_B} stroke="var(--warn)" strokeWidth="1" strokeDasharray="3 2" />
              <text x={mk.x + 2} y={PAD_T + 8} fontSize="8" fill="var(--warn)">{mk.versionTag.slice(0, 16)}</text>
            </g>
          ))}
          <path d={buildStepPath(points)} fill="none" stroke="var(--accent)" strokeWidth="2" />
          {points.map((pt, i) => (
            <circle key={`${pt.label}-${i}`} cx={pt.x} cy={pt.y} r="2.6" fill="var(--accent)">
              <title>{`${pt.label}: ${formatLatest ? formatLatest(pt.value) : `${pt.value}${unit}`} (${pt.versionTag || "untagged"})`}</title>
            </circle>
          ))}
          <text x={PAD_L} y={H - 5} fontSize="9" fill="var(--muted)">{points[0]?.label}</text>
          <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{latest?.label}</text>
        </svg>
      )}
    </div>
  );
}
