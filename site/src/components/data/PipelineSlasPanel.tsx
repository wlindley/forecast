import { useState, type ReactElement } from "react";
import type {
  HistoryPoint,
  PipelineBackupsPayload,
  PipelineHealthPayload,
  PipelineIngestRunsPayload,
  PipelineReconciliationPayload,
  PipelineReconciliationSourceSummary,
  PipelineSourceHealth,
  PipelineWindowKey,
} from "../../data/types";
import { formatLocalDateTime, formatUtcIso } from "../../data/timeFormat";
import type { ViewId } from "../../state/viewRoutes";
import { InspectorShell } from "../InspectorShell";
import { PipelineSlasTrendGrid, SourceSummaryDeck } from "./PipelineSlasCharts";
import {
  completenessBarTone,
  formatBackupBytes,
  formatPipelineDuration,
  pipelinePillClass,
  statusGlyph,
  summarizePipelineKpis,
} from "./dataModels";

const COMP_WINDOWS: readonly PipelineWindowKey[] = ["24h", "7d", "30d"];

function UtcStamp({ value }: { readonly value: number | string }): ReactElement {
  const iso = formatUtcIso(value);
  const tIdx = iso.indexOf("T");
  const datePart = tIdx > 0 ? iso.slice(0, tIdx) : iso;
  const timePart = tIdx > 0 ? iso.slice(tIdx + 1) : "";
  return (
    <>
      <span className="nowrap-inline">UTC {datePart}</span>
      {timePart ? <> <span className="nowrap-inline">{timePart}</span></> : null}
    </>
  );
}

function PipelineKpiStrip({ data }: { readonly data: PipelineHealthPayload }): ReactElement {
  const kpi = summarizePipelineKpis(data);
  const bkTileCls = kpi.backupStatus === "stale" ? "err" : kpi.backupStatus === "warn" ? "warn" : "";
  const bkSla = `SLA ${formatPipelineDuration(data.backups.warnAfterSeconds)} / ${formatPipelineDuration(data.backups.staleAfterSeconds)}`;
  return (
    <section className="kpi-4-grid" aria-label="Pipeline SLA summary">
      <div className={`kpi-tile ${kpi.feedsTone === "ok" ? "" : kpi.feedsTone}`}>
        <div className="kpi-label"><span>Feeds Healthy</span><span className={pipelinePillClass(kpi.feedsTone === "err" ? "stale" : kpi.feedsTone)}>{kpi.healthyFeeds}/{kpi.totalFeeds}</span></div>
        <div className="kpi-val">{kpi.healthyFeeds} / {kpi.totalFeeds}</div>
        <div className="kpi-sub"><UtcStamp value={data.nowUtc} /></div>
      </div>
      <div className={`kpi-tile ${kpi.compTone === "ok" ? "" : kpi.compTone}`}>
        <div className="kpi-label"><span>24h Completeness</span></div>
        <div className="kpi-val">{kpi.worstComp24hPct === null ? "—" : `${kpi.worstComp24hPct.toFixed(1)}%`}</div>
        <div className="kpi-sub">Floor: {kpi.worstComp24hSource}</div>
      </div>
      <div className={`kpi-tile ${bkTileCls}`}>
        <div className="kpi-label"><span>Latest Backup Age</span><span className={pipelinePillClass(kpi.backupStatus)}>{kpi.backupStatus}</span></div>
        <div className="kpi-val">{formatPipelineDuration(kpi.backupAgeSeconds)}</div>
        <div className="kpi-sub">{bkSla}</div>
      </div>
      <div className={`kpi-tile ${kpi.pollErrors24h > 0 ? "err" : ""}`}>
        <div className="kpi-label"><span>24h Poll Errors</span></div>
        <div className="kpi-val">{kpi.pollErrors24h}</div>
        <div className="kpi-sub">{kpi.pollOk24h}/{kpi.pollTotal24h} runs ok</div>
      </div>
    </section>
  );
}

function SourceSlaSection({ src, timeZone }: { readonly src: PipelineSourceHealth; readonly timeZone?: string }): ReactElement {
  return (
    <div className="insp-section">
      <div className="insp-row-head">
        <strong>{src.displayName}</strong>
        <span className="pill pill--accent">{src.mode === "live" ? "Live" : "Reconciled"}</span>
      </div>
      <div className="insp-kv-grid insp-block-gap">
        <div className="insp-kv"><div className="insp-k">Freshness Lag</div><div className="insp-v">{formatPipelineDuration(src.lagSeconds)}</div></div>
        <div className="insp-kv"><div className="insp-k">SLA Bounds</div><div className="insp-v">{formatPipelineDuration(src.warnAfterSeconds)} / {formatPipelineDuration(src.staleAfterSeconds)}</div></div>
        <div className="insp-kv"><div className="insp-k">Observations</div><div className="insp-v">{src.observationCount.toLocaleString("en-US")}</div></div>
        <div className="insp-kv"><div className="insp-k">Entities</div><div className="insp-v">{src.entityCount.toLocaleString("en-US")}</div></div>
      </div>
      <div className="insp-meta-line">Latest UTC: {src.latestUtc === null ? "—" : formatUtcIso(src.latestUtc)}</div>
      <div className="insp-meta-line">Local: {src.latestUtc === null ? "—" : formatLocalDateTime(src.latestUtc, timeZone)}</div>
    </div>
  );
}

function SourceCompletenessSection({ src }: { readonly src: PipelineSourceHealth }): ReactElement {
  return (
    <div className="insp-section">
      <div className="card-title insp-section-title">5m Completeness (24h / 7d / 30d)</div>
      <div className="bar-list">
        {COMP_WINDOWS.map((win) => {
          const w = src.completeness[win];
          return (
            <div key={win} className="bar-row">
              <span className="bar-label mono">{win}</span>
              <div className="bar-track"><div className={`bar-fill ${completenessBarTone(w.completenessPct)}`} style={{ width: `${Math.max(0, Math.min(100, w.completenessPct))}%` }} /></div>
              <span className="bar-val mono">{w.completenessPct.toFixed(1)}%</span>
              <span className="bar-detail mono meta">{w.validSlots}/{w.expectedSlots}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SourceInspectorBody({
  src,
  recon,
  timeZone,
  onNavigate,
  onCloseMobile,
}: {
  readonly src: PipelineSourceHealth;
  readonly recon: PipelineReconciliationSourceSummary | undefined;
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onCloseMobile: () => void;
}): ReactElement {
  return (
    <>
      <SourceSlaSection src={src} timeZone={timeZone} />
      <SourceCompletenessSection src={src} />
      <div className="insp-section">
        <div className="card-title insp-section-title">Parity Audit</div>
        {recon ? (
          <div className="insp-kv-grid">
            <div className="insp-kv"><div className="insp-k">Mean |Diff|</div><div className="insp-v">{recon.meanAbsDiffKw === null ? "n/a" : `${recon.meanAbsDiffKw.toFixed(2)} kW`}</div></div>
            <div className="insp-kv"><div className="insp-k">Missing Live</div><div className="insp-v">{recon.totalMissingLiveSlots}</div></div>
          </div>
        ) : <p className="meta">No parity audit records for {src.sourceId}.</p>}
        <button type="button" className="cross-link-btn" onClick={() => { onCloseMobile(); onNavigate("forecast", { horizon: "1w" }); }}>
          <span>Check Forecast Impact</span>
          <span>Forecast →</span>
        </button>
      </div>
    </>
  );
}

function BackupInspectorBody({
  backups,
  timeZone,
  onNavigate,
  onCloseMobile,
}: {
  readonly backups: PipelineBackupsPayload;
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onCloseMobile: () => void;
}): ReactElement {
  const latest = backups.latest;
  return (
    <div className="insp-section">
      <div className="insp-row-head"><strong>GCS Parquet Backups</strong><span className={pipelinePillClass(backups.healthStatus)}>{backups.healthStatus}</span></div>
      {latest ? (
        <>
          <div className="insp-kv-grid insp-block-gap">
            <div className="insp-kv"><div className="insp-k">Latest Age</div><div className="insp-v">{formatPipelineDuration(latest.ageSeconds)}</div></div>
            <div className="insp-kv"><div className="insp-k">SLA Bounds</div><div className="insp-v">{formatPipelineDuration(backups.warnAfterSeconds)} / {formatPipelineDuration(backups.staleAfterSeconds)}</div></div>
            <div className="insp-kv"><div className="insp-k">Snapshot Size</div><div className="insp-v">{formatBackupBytes(latest.totalBytes)}</div></div>
            <div className="insp-kv"><div className="insp-k">Files / Count</div><div className="insp-v">{latest.fileCount} / {backups.totalCount}</div></div>
          </div>
          <div className="insp-meta-line">Snapshot: {latest.snapshotId} · SHA {latest.manifestSha256Prefix}</div>
          <div className="insp-meta-line">Created UTC: {formatUtcIso(latest.createdUtc)} ({formatLocalDateTime(latest.createdUtc, timeZone)})</div>
          <p className="insp-prose">Bucket URI is redacted on the public status branch.</p>
        </>
      ) : <p className="meta">No GCS backup snapshots recorded yet.</p>}
      <button type="button" className="cross-link-btn" onClick={() => { onCloseMobile(); onNavigate("forecast", { horizon: "1w" }); }}>
        <span>Check Forecast Impact</span><span>Forecast →</span>
      </button>
    </div>
  );
}

function FeedRowButton({
  id,
  title,
  sub,
  status,
  badgeText,
  selected,
  onSelect,
}: {
  readonly id: string;
  readonly title: string;
  readonly sub: string;
  readonly status: string;
  readonly badgeText: string;
  readonly selected: boolean;
  readonly onSelect: (id: string) => void;
}): ReactElement {
  return (
    <button type="button" className={`op-row ${selected ? "selected" : ""}`} data-feed-row={id} onClick={() => onSelect(id)}>
      <div className="op-row-main">
        <span className="op-row-title"><span className="trunc">{title}</span></span>
        <span className="op-row-sub">{sub}</span>
      </div>
      <div className="op-row-right">
        <span className={pipelinePillClass(status)}>{statusGlyph(status)} {badgeText}</span>
      </div>
    </button>
  );
}

function FeedRowsCard({ data, selectedId, onSelect }: { readonly data: PipelineHealthPayload; readonly selectedId: string; readonly onSelect: (id: string) => void }): ReactElement {
  const bk = data.backups;
  return (
    <section className="card">
      <div className="card-header"><span className="card-title">Feeds &amp; Backups</span><span className="card-meta"><UtcStamp value={data.nowUtc} /></span></div>
      <div className="op-list">
        {data.sources.map((src) => (
          <FeedRowButton key={src.sourceId} id={src.sourceId} title={src.displayName} sub={`24h ${src.completeness["24h"].completenessPct.toFixed(1)}% · 30d ${src.completeness["30d"].completenessPct.toFixed(1)}%`} status={src.healthStatus} badgeText={formatPipelineDuration(src.lagSeconds)} selected={selectedId === src.sourceId} onSelect={onSelect} />
        ))}
        <FeedRowButton id="backup" title="GCS Parquet Backups" sub={bk.latest ? `${formatBackupBytes(bk.latest.totalBytes)} · ${bk.latest.fileCount} files` : "No snapshots"} status={bk.healthStatus} badgeText={formatPipelineDuration(bk.latest?.ageSeconds ?? null)} selected={selectedId === "backup"} onSelect={onSelect} />
      </div>
    </section>
  );
}

function IngestRunsDrawer({ ingestRuns, timeZone }: { readonly ingestRuns: PipelineIngestRunsPayload; readonly timeZone?: string }): ReactElement {
  return (
    <details className="tier3">
      <summary><span>Ingest Run Log ({ingestRuns.recent.length} recent)</span><span className="tier3-meta mono">24h {ingestRuns.summary24h.ok}/{ingestRuns.summary24h.total} ok · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        {ingestRuns.recent.length === 0 ? <p className="meta">No ingest runs recorded yet.</p> : (
          <div className="qtable-wrap">
            <table className="qtable">
              <thead><tr><th>Run</th><th>Source</th><th>Cmd</th><th>Status</th><th className="r">Started</th><th className="r">Dur</th><th className="r">Rows</th></tr></thead>
              <tbody>
                {ingestRuns.recent.map((r) => (
                  <tr key={r.runId}>
                    <td className="mono">#{r.runId}</td><td className="mono">{r.source}</td><td className="mono">{r.command}</td>
                    <td><span className={pipelinePillClass(r.status)}>{r.status}</span></td>
                    <td className="r mono" title={formatUtcIso(r.startedUtc)}>{formatLocalDateTime(r.startedUtc, timeZone)}</td>
                    <td className="r mono">{formatPipelineDuration(r.durationSeconds)}</td><td className="r mono">{r.rowsWritten.toLocaleString("en-US")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </details>
  );
}

function ParityAuditDrawer({ reconciliation, timeZone }: { readonly reconciliation: PipelineReconciliationPayload; readonly timeZone?: string }): ReactElement {
  return (
    <details className="tier3">
      <summary><span>Parity Audit ({reconciliation.recentAudits.length} audits)</span><span className="tier3-meta mono">{reconciliation.sources.length} source(s) · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        {reconciliation.recentAudits.length === 0 ? <p className="meta">No reconciliation audit rows recorded yet.</p> : (
          <div className="qtable-wrap">
            <table className="qtable">
              <thead><tr><th>Source</th><th>Date</th><th className="r">Matched</th><th className="r">Missing</th><th className="r">Mean |Diff|</th><th className="r">Reconciled</th></tr></thead>
              <tbody>
                {reconciliation.recentAudits.map((row) => (
                  <tr key={`${row.source}-${row.tradingDate}`}>
                    <td className="mono">{row.source}</td><td className="mono">{row.tradingDate}</td><td className="r mono">{row.matchedSlots}</td>
                    <td className="r mono">{row.missingLiveSlots}</td>
                    <td className="r mono">{row.meanAbsDiffKw === null ? "—" : `${row.meanAbsDiffKw.toFixed(2)} kW`}</td>
                    <td className="r mono" title={formatUtcIso(row.reconciledUtc)}>{formatLocalDateTime(row.reconciledUtc, timeZone)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </details>
  );
}

function BackupHistoryDrawer({ backups, timeZone }: { readonly backups: PipelineBackupsPayload; readonly timeZone?: string }): ReactElement {
  return (
    <details className="tier3">
      <summary><span>Backup History ({backups.recent.length} snapshots)</span><span className="tier3-meta mono">{backups.totalCount} total · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        {backups.recent.length === 0 ? <p className="meta">No backup snapshots recorded yet.</p> : (
          <div className="qtable-wrap">
            <table className="qtable">
              <thead><tr><th>Snapshot</th><th className="r">Created</th><th className="r">Age</th><th className="r">Files</th><th className="r">Size</th><th>SHA</th></tr></thead>
              <tbody>
                {backups.recent.map((bk) => (
                  <tr key={bk.snapshotId}>
                    <td className="mono">{bk.snapshotId}</td>
                    <td className="r mono" title={formatUtcIso(bk.createdUtc)}>{formatLocalDateTime(bk.createdUtc, timeZone)}</td>
                    <td className="r mono">{formatPipelineDuration(bk.ageSeconds)}</td><td className="r mono">{bk.fileCount}</td>
                    <td className="r mono">{formatBackupBytes(bk.totalBytes)}</td><td className="mono">{bk.manifestSha256Prefix}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </details>
  );
}

export function PipelineSlasPanel({
  data,
  history,
  selectedFeedId,
  timeZone,
  onSelectFeed,
  onNavigate,
  onScrubLockChange,
}: {
  readonly data: PipelineHealthPayload;
  readonly history: readonly HistoryPoint[];
  readonly selectedFeedId: string;
  readonly timeZone?: string;
  readonly onSelectFeed: (feedId: string) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [mobileOpen, setMobileOpen] = useState(false);
  const resolvedId = selectedFeedId === "backup" || data.sources.some((s) => s.sourceId === selectedFeedId) ? selectedFeedId : (data.sources[0]?.sourceId ?? "backup");
  const activeSource = data.sources.find((s) => s.sourceId === resolvedId) ?? null;
  const activeRecon = activeSource ? data.reconciliation.sources.find((r) => r.sourceId === activeSource.sourceId) : undefined;
  const handleSelect = (id: string): void => { onSelectFeed(id); setMobileOpen(true); };
  const inspStatus = activeSource ? activeSource.healthStatus : data.backups.healthStatus;
  return (
    <div className="stack">
      <PipelineKpiStrip data={data} />
      <SourceSummaryDeck sources={data.sources} dailySeries={data.dailyCompleteness30d} selectedId={resolvedId} onSelect={handleSelect} />
      <div className="bench-grid">
        <div className="bench-main">
          <FeedRowsCard data={data} selectedId={resolvedId} onSelect={handleSelect} />
          <PipelineSlasTrendGrid dailySeries={data.dailyCompleteness30d} backups={data.backups} history={history} timeZone={timeZone} onScrubLockChange={onScrubLockChange} />
          <IngestRunsDrawer ingestRuns={data.ingestRuns} timeZone={timeZone} />
          <ParityAuditDrawer reconciliation={data.reconciliation} timeZone={timeZone} />
          <BackupHistoryDrawer backups={data.backups} timeZone={timeZone} />
        </div>
        <InspectorShell title="Feed SLA Inspector" badge={<span className={pipelinePillClass(inspStatus)}>{inspStatus}</span>} mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)}>
          {activeSource ? <SourceInspectorBody src={activeSource} recon={activeRecon} timeZone={timeZone} onNavigate={onNavigate} onCloseMobile={() => setMobileOpen(false)} /> : <BackupInspectorBody backups={data.backups} timeZone={timeZone} onNavigate={onNavigate} onCloseMobile={() => setMobileOpen(false)} />}
        </InspectorShell>
      </div>
    </div>
  );
}
