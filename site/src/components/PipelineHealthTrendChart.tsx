/**
 * Zero-dependency 30-day daily completeness and freshness trend SVG charts.
 *
 * User docs:
 *   Renders per-source 30-day 5m completeness percentage charts from
 *   `dailyCompleteness30d`, plus snapshot lag history from `HistoryPoint[]`
 *   when multi-day history is available.
 *
 * Maintainer docs:
 *   Depends only on `../data/{timeFormat,types}`. Uses `:root` CSS custom
 *   properties exclusively (zero raw color literals).
 */
import type { ReactElement } from "react";
import { formatLocalIsoDate } from "../data/timeFormat";
import type {
  HistoryPoint,
  PipelineDailyCompletenessSeries,
  PipelineDailyPoint,
} from "../data/types";

const W = 320;
const H = 112;
const PAD_L = 36;
const PAD_R = 10;
const PAD_T = 14;
const PAD_B = 22;

function buildPath(pts: readonly { readonly x: number; readonly y: number }[]): string {
  return pts
    .map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(" ");
}

function CompletenessChartCard({
  series,
}: {
  readonly series: PipelineDailyCompletenessSeries;
}): ReactElement {
  const days = series.days;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const coords = days.map((d: PipelineDailyPoint, i: number) => ({
    x: days.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (i / (days.length - 1)) * plotW,
    y: PAD_T + plotH - (Math.max(0, Math.min(100, d.completenessPct)) / 100) * plotH,
    point: d,
  }));
  const latest = days[days.length - 1];
  const latestLabel = latest ? `${latest.completenessPct.toFixed(1)}%` : "—";
  return (
    <div className="trend-card">
      <div className="trend-head">
        <span className="kpi-label">{series.displayName} (30d daily 5m %)</span>
        <span className="mono">{latestLabel}</span>
      </div>
      {coords.length === 0 ? (
        <p className="meta">Awaiting daily completeness history.</p>
      ) : (
        <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${series.displayName} 30-day completeness chart`}>
          <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={PAD_T + plotH * 0.05} x2={W - PAD_R} y2={PAD_T + plotH * 0.05} stroke="var(--ok)" strokeWidth="1" strokeDasharray="3 3" />
          <text x={PAD_L - 4} y={PAD_T + 4} textAnchor="end" fontSize="9" fill="var(--muted)">100%</text>
          <text x={PAD_L - 4} y={H - PAD_B + 3} textAnchor="end" fontSize="9" fill="var(--muted)">0%</text>
          <path d={buildPath(coords)} fill="none" stroke="var(--accent)" strokeWidth="2" />
          {coords.map((c) => (
            <circle key={c.point.date} cx={c.x} cy={c.y} r="2.3" fill={c.point.completenessPct < 95 ? "var(--warn)" : "var(--accent)"}>
              <title>{`${c.point.date}: ${c.point.completenessPct.toFixed(2)}% (${c.point.validSlots}/${c.point.expectedSlots} slots)`}</title>
            </circle>
          ))}
          <text x={PAD_L} y={H - 5} fontSize="9" fill="var(--muted)">{days[0]?.date}</text>
          <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{latest?.date}</text>
        </svg>
      )}
    </div>
  );
}

function FreshnessHistoryCard({
  history,
  timeZone,
}: {
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  const rows = history
    .map((pt) => {
      const age = pt.metrics.backupAgeSeconds;
      const hrs = typeof age === "number" && Number.isFinite(age) ? age / 3600 : null;
      return hrs === null ? null : { label: formatLocalIsoDate(pt.timestamp, timeZone), hrs };
    })
    .filter((r): r is { readonly label: string; readonly hrs: number } => r !== null);
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxY = Math.max(48, ...rows.map((r) => Math.ceil(r.hrs)));
  const coords = rows.map((r, i) => ({
    x: rows.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (i / (rows.length - 1)) * plotW,
    y: PAD_T + plotH - (Math.max(0, r.hrs) / maxY) * plotH,
    row: r,
  }));
  const latest = rows[rows.length - 1];
  return (
    <div className="trend-card">
      <div className="trend-head">
        <span className="kpi-label">Backup Age History (hours)</span>
        <span className="mono">{latest ? `${latest.hrs.toFixed(1)}h` : "—"}</span>
      </div>
      {coords.length === 0 ? (
        <p className="meta">Awaiting snapshot history points.</p>
      ) : (
        <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Backup age history chart">
          <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="var(--border)" strokeWidth="1" />
          <text x={PAD_L - 4} y={PAD_T + 4} textAnchor="end" fontSize="9" fill="var(--muted)">{maxY}h</text>
          <text x={PAD_L - 4} y={H - PAD_B + 3} textAnchor="end" fontSize="9" fill="var(--muted)">0h</text>
          <path d={buildPath(coords)} fill="none" stroke="var(--accent)" strokeWidth="2" />
          {coords.map((c, idx) => (
            <circle key={`${c.row.label}-${idx}`} cx={c.x} cy={c.y} r="2.4" fill={c.row.hrs > 30 ? "var(--warn)" : "var(--ok)"}>
              <title>{`${c.row.label}: ${c.row.hrs.toFixed(1)}h`}</title>
            </circle>
          ))}
          <text x={PAD_L} y={H - 5} fontSize="9" fill="var(--muted)">{rows[0]?.label}</text>
          <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize="9" fill="var(--muted)">{latest?.label}</text>
        </svg>
      )}
    </div>
  );
}

export function PipelineHealthTrendSection({
  dailySeries,
  history,
  timeZone,
}: {
  readonly dailySeries: readonly PipelineDailyCompletenessSeries[];
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>30-Day Completeness &amp; Freshness Trends</h2>
        <span className="meta">UTC daily 5m completeness + snapshot history</span>
      </div>
      <div className="trend-grid">
        {dailySeries.map((series) => (
          <CompletenessChartCard key={series.sourceId} series={series} />
        ))}
        <FreshnessHistoryCard history={history} timeZone={timeZone} />
      </div>
    </section>
  );
}
