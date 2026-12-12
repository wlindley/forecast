/**
 * Presentational cards for the Data Pipeline Health page (`#/pipeline_health`).
 *
 * User docs:
 *   Renders all 5 operational cards: Source Freshness & Lag, 5m Completeness
 *   (24h/7d/30d), Reconciliation Parity, Recent Ingest/Reconcile Runs, and
 *   Redacted GCS Backup Status.
 *
 * Maintainer docs:
 *   Depends on `./StatusBadge` and `../data/{timeFormat,types}`. Displays all
 *   timestamps in the viewer's local timezone with UTC ISO hover titles.
 */
import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso } from "../data/timeFormat";
import type {
  PipelineBackupsPayload,
  PipelineHealthStatus,
  PipelineIngestRunsPayload,
  PipelineReconciliationPayload,
  PipelineSourceHealth,
  PipelineWindowKey,
  SectionStatus,
} from "../data/types";
import { StatusBadge } from "./StatusBadge";

const WINDOWS: readonly PipelineWindowKey[] = ["24h", "7d", "30d"];

function formatDuration(seconds: number | null): string {
  if (seconds === null) return "—";
  if (seconds < 60) return `${seconds}s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  if (seconds < 86400) return `${(seconds / 3600).toFixed(1)}h`;
  return `${(seconds / 86400).toFixed(1)}d`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function healthPillClass(status: PipelineHealthStatus | string): string {
  if (status === "ok") return "pill pill--ok";
  if (status === "warn") return "pill pill--warn";
  if (status === "stale" || status === "error") return "pill pill--err";
  return "pill";
}

function completenessTone(pct: number): string {
  if (pct >= 98) return "bar-fill--ok";
  if (pct >= 90) return "bar-fill--warn";
  return "bar-fill--err";
}

export function SourceFreshnessCard({
  title,
  status,
  summary,
  sources,
  timeZone,
}: {
  readonly title: string;
  readonly status: SectionStatus;
  readonly summary: string;
  readonly sources: readonly PipelineSourceHealth[];
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title} — Source Freshness &amp; Lag</h2>
          <p className="meta">{summary}</p>
        </div>
        <StatusBadge status={status} />
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Source</th>
              <th>Mode</th>
              <th>Health</th>
              <th>Lag</th>
              <th>SLA (Warn / Stale)</th>
              <th>Latest Observation</th>
              <th>Observations</th>
              <th>Entities</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((src) => (
              <tr key={src.sourceId}>
                <td>
                  <strong>{src.displayName}</strong>{" "}
                  <span className="mono meta">({src.sourceId})</span>
                </td>
                <td>
                  <span className={`pill ${src.mode === "live" ? "pill--accent" : ""}`}>
                    {src.mode === "live" ? "Live" : "Reconciled Only"}
                  </span>
                </td>
                <td><span className={healthPillClass(src.healthStatus)}>{src.healthStatus}</span></td>
                <td className="mono">{formatDuration(src.lagSeconds)}</td>
                <td className="mono meta">
                  {formatDuration(src.warnAfterSeconds)} / {formatDuration(src.staleAfterSeconds)}
                </td>
                <td className="mono" title={src.latestUtc === null ? undefined : formatUtcIso(src.latestUtc)}>
                  {src.latestUtc === null ? "—" : formatLocalDateTime(src.latestUtc, timeZone)}
                </td>
                <td className="mono">{src.observationCount.toLocaleString("en-US")}</td>
                <td className="mono">{src.entityCount.toLocaleString("en-US")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function CompletenessCard({
  sources,
}: {
  readonly sources: readonly PipelineSourceHealth[];
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>5-Minute Completeness (24h / 7d / 30d)</h2>
        <span className="meta">Native 5m slots across trailing windows</span>
      </div>
      <div className="stack">
        {sources.map((src) => (
          <div key={src.sourceId} className="trend-card">
            <div className="trend-head">
              <strong>{src.displayName}</strong>
              <span className="mono meta">{src.sourceId}</span>
            </div>
            <div className="bar-list">
              {WINDOWS.map((win) => {
                const row = src.completeness[win];
                return (
                  <div key={win} className="bar-row">
                    <span className="bar-label mono">{win} window</span>
                    <div className="bar-track" aria-hidden="true">
                      <div
                        className={`bar-fill ${completenessTone(row.completenessPct)}`}
                        style={{ width: `${Math.max(0, Math.min(100, row.completenessPct))}%` }}
                      />
                    </div>
                    <span className="bar-val mono">{row.completenessPct.toFixed(1)}%</span>
                    <span className="bar-detail mono meta">
                      {row.validSlots}/{row.expectedSlots} slots · {row.activeEntities.toFixed(1)} active
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function ReconciliationParityCard({
  reconciliation,
  timeZone,
}: {
  readonly reconciliation: PipelineReconciliationPayload;
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Reconciliation Parity</h2>
        <span className="meta">Live vs. official historical daily reconciliation audit</span>
      </div>
      {reconciliation.sources.length === 0 && reconciliation.recentAudits.length === 0 ? (
        <p className="meta">No reconciliation audit rows recorded yet.</p>
      ) : (
        <div className="stack">
          <div className="kpi-grid">
            {reconciliation.sources.map((s) => (
              <div key={s.sourceId} className="pincer-tile">
                <div className="kpi-label">{s.sourceId} ({s.auditDays}d audited)</div>
                <div className="kpi-value mono">
                  {s.meanAbsDiffKw === null ? "n/a" : `${s.meanAbsDiffKw.toFixed(2)} kW mean`}
                </div>
                <p className="meta">
                  Max diff: {s.maxAbsDiffKw === null ? "n/a" : `${s.maxAbsDiffKw.toFixed(2)} kW`} ·
                  Matched {s.totalMatchedSlots.toLocaleString("en-US")} · Missing live {s.totalMissingLiveSlots}
                </p>
              </div>
            ))}
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Trading Date</th>
                  <th>Reconciled At</th>
                  <th>Matched Slots</th>
                  <th>Missing Live</th>
                  <th>Mean |Diff| kW</th>
                  <th>Max |Diff| kW</th>
                </tr>
              </thead>
              <tbody>
                {reconciliation.recentAudits.map((row) => (
                  <tr key={`${row.source}-${row.tradingDate}`}>
                    <td className="mono">{row.source}</td>
                    <td className="mono">{row.tradingDate}</td>
                    <td className="mono" title={formatUtcIso(row.reconciledUtc)}>
                      {formatLocalDateTime(row.reconciledUtc, timeZone)}
                    </td>
                    <td className="mono">{row.matchedSlots}</td>
                    <td className="mono">{row.missingLiveSlots}</td>
                    <td className="mono">{row.meanAbsDiffKw === null ? "—" : row.meanAbsDiffKw.toFixed(2)}</td>
                    <td className="mono">{row.maxAbsDiffKw === null ? "—" : row.maxAbsDiffKw.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

export function IngestRunsCard({
  ingestRuns,
  timeZone,
}: {
  readonly ingestRuns: PipelineIngestRunsPayload;
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Recent Ingest &amp; Reconcile Runs</h2>
        <div className="pill-row" style={{ marginBottom: 0 }}>
          <span className="pill pill--ok">24h: {ingestRuns.summary24h.ok}/{ingestRuns.summary24h.total} ok</span>
          {ingestRuns.summary24h.error > 0 && (
            <span className="pill pill--err">24h errors: {ingestRuns.summary24h.error}</span>
          )}
          <span className="pill">7d: {ingestRuns.summary7d.ok}/{ingestRuns.summary7d.total} ok</span>
        </div>
      </div>
      {ingestRuns.recent.length === 0 ? (
        <p className="meta">No ingest runs recorded yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Command</th>
                <th>Source</th>
                <th>Status</th>
                <th>Started</th>
                <th>Duration</th>
                <th>Rows Written</th>
              </tr>
            </thead>
            <tbody>
              {ingestRuns.recent.map((run) => (
                <tr key={run.runId}>
                  <td className="mono">#{run.runId}</td>
                  <td className="mono">{run.command}</td>
                  <td className="mono">{run.source}</td>
                  <td><span className={healthPillClass(run.status)}>{run.status}</span></td>
                  <td className="mono" title={formatUtcIso(run.startedUtc)}>
                    {formatLocalDateTime(run.startedUtc, timeZone)}
                  </td>
                  <td className="mono">{formatDuration(run.durationSeconds)}</td>
                  <td className="mono">{run.rowsWritten.toLocaleString("en-US")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function GcsBackupCard({
  backups,
  timeZone,
}: {
  readonly backups: PipelineBackupsPayload;
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>GCS Backup Status</h2>
        <span className={healthPillClass(backups.healthStatus)}>
          {backups.healthStatus} (SLA {formatDuration(backups.warnAfterSeconds)} / {formatDuration(backups.staleAfterSeconds)})
        </span>
      </div>
      {backups.latest === null ? (
        <p className="meta">No GCS backup snapshots recorded yet.</p>
      ) : (
        <div className="stack">
          <div className="kpi-grid">
            <div className="pincer-tile">
              <div className="kpi-label">Latest Snapshot Age</div>
              <div className="kpi-value mono">{formatDuration(backups.latest.ageSeconds)}</div>
              <p className="meta mono" title={formatUtcIso(backups.latest.createdUtc)}>
                {formatLocalDateTime(backups.latest.createdUtc, timeZone)}
              </p>
            </div>
            <div className="pincer-tile">
              <div className="kpi-label">Snapshot Size</div>
              <div className="kpi-value mono">{formatBytes(backups.latest.totalBytes)}</div>
              <p className="meta">{backups.latest.fileCount} files · {backups.totalCount} total snapshots</p>
            </div>
            <div className="pincer-tile">
              <div className="kpi-label">Manifest SHA-256</div>
              <div className="kpi-value mono">{backups.latest.manifestSha256Prefix}</div>
              <p className="meta">Bucket URI redacted on public status branch</p>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Snapshot ID</th>
                  <th>Created</th>
                  <th>Age</th>
                  <th>Files</th>
                  <th>Size</th>
                  <th>SHA-256 Prefix</th>
                </tr>
              </thead>
              <tbody>
                {backups.recent.map((bk) => (
                  <tr key={bk.snapshotId}>
                    <td className="mono">{bk.snapshotId}</td>
                    <td className="mono" title={formatUtcIso(bk.createdUtc)}>
                      {formatLocalDateTime(bk.createdUtc, timeZone)}
                    </td>
                    <td className="mono">{formatDuration(bk.ageSeconds)}</td>
                    <td className="mono">{bk.fileCount}</td>
                    <td className="mono">{formatBytes(bk.totalBytes)}</td>
                    <td className="mono">{bk.manifestSha256Prefix}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
