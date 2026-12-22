import { useState, type ReactElement } from "react";
import type {
  OpsAgentWindowSummary,
  OpsHarnessPayload,
  OpsQuotaPayload,
  OpsSpendWindow,
  OpsWindowKey,
  OpsWorkflowHealthItem,
  OpsWorkflowRunItem,
} from "../../data/opsHarnessTypes";
import type { HistoryPoint, SiteManifest } from "../../data/types";
import { formatLocalDateTime, formatUtcIso } from "../../data/timeFormat";
import type { SystemHealthSummary } from "../../state/triage";
import { InspectorShell } from "../InspectorShell";
import { SyncedOpsTrendCharts } from "./OpsSpendCharts";
import {
  CLAUDE_PAUSE_CAP_PCT,
  OPS_WINDOW_LABELS,
  WORKLOAD_LABELS,
  WORKLOAD_ORDER,
  buildUnifiedFamilyRows,
  conclusionPillClass,
  formatOpsDuration,
  formatOpsTokens,
  isWorkflowFailing,
  type OpsInspectSelection,
} from "./opsModels";

function ClaudeQuotaTile({ quota }: { readonly quota: OpsQuotaPayload }): ReactElement {
  const pct = quota.claudeWeeklyUsedPct ?? 0;
  const hit = quota.available && pct >= CLAUDE_PAUSE_CAP_PCT;
  return (
    <div className={`kpi-tile ${hit ? "err" : ""}`}>
      <div className="kpi-label"><span>Claude Weekly Quota</span><span className={`pill ${hit ? "pill--err" : "pill--ok"}`}>{hit ? "▲ ≥75% Cap" : "✓ OK"}</span></div>
      <div className="kpi-val">{quota.available && quota.claudeWeeklyUsedPct !== null ? `${quota.claudeWeeklyUsedPct.toFixed(1)}%` : "—"}</div>
      <div className="bullet-track" aria-label="Claude weekly quota vs 75% pause cap">
        <div className={`bullet-fill ${hit ? "err" : pct >= 60 ? "warn" : "ok"}`} style={{ width: `${Math.max(0, Math.min(100, pct))}%` }} />
        <div className="bullet-tick" style={{ left: `${CLAUDE_PAUSE_CAP_PCT}%` }} title="75% pause cap" />
      </div>
      <div className="kpi-sub">75% pause cap · 5h {quota.claudeFiveHourUsedPct !== null ? `${quota.claudeFiveHourUsedPct.toFixed(1)}%` : "—"}</div>
    </div>
  );
}

function OpsKpiGrid({ data, windowKey }: { readonly data: OpsHarnessPayload; readonly windowKey: OpsWindowKey }): ReactElement {
  const spend = data.spendAndQuota.windows[windowKey];
  const agent = data.agentThroughput.windows[windowKey];
  const rel = data.autoDeploy.release;
  const failingWfCount = data.workflowHealth.filter(isWorkflowFailing).length;
  return (
    <section className="kpi-4-grid" aria-label="Ops and spend KPIs">
      <ClaudeQuotaTile quota={data.spendAndQuota.quota} />
      <div className="kpi-tile">
        <div className="kpi-label"><span>Est. API-Equiv. $</span><span className="pill pill--accent">{OPS_WINDOW_LABELS[windowKey]}</span></div>
        <div className="kpi-val">${spend.estimatedUsd.toFixed(2)}</div>
        <div className="kpi-sub">{formatOpsTokens(spend.totalTokens)} tok · Subscription est. (not GCP billing)</div>
      </div>
      <div className={`kpi-tile ${agent.errorRuns > 0 ? "warn" : ""}`}>
        <div className="kpi-label"><span>Agent Runs</span><span className="mono">{agent.successRatePct !== null ? `${agent.successRatePct.toFixed(1)}%` : "—"}</span></div>
        <div className="kpi-val">{agent.okRuns} / {agent.totalRuns}</div>
        <div className="kpi-sub">p50 {formatOpsDuration(agent.medianDurationSeconds)} · p95 {formatOpsDuration(agent.p95DurationSeconds)}</div>
      </div>
      <div className={`kpi-tile ${failingWfCount > 0 ? "err" : ""}`}>
        <div className="kpi-label"><span>Deploy · Workflows</span><span className={`pill ${failingWfCount > 0 ? "pill--err" : "pill--ok"}`}>{failingWfCount > 0 ? `${failingWfCount} fail` : "✓ OK"}</span></div>
        <div className="kpi-val">{rel.available && rel.shortSha ? rel.shortSha : "—"}</div>
        <div className="kpi-sub">Deploy 30d {data.autoDeploy.passRate30dPct !== null ? `${data.autoDeploy.passRate30dPct.toFixed(0)}%` : "—"} · {rel.unitCount} units</div>
      </div>
    </section>
  );
}

function UnifiedModelFamilyCard({
  spend,
  agent,
  quota,
  windowKey,
  rateTableVersion,
}: {
  readonly spend: OpsSpendWindow;
  readonly agent: OpsAgentWindowSummary;
  readonly quota: OpsQuotaPayload;
  readonly windowKey: OpsWindowKey;
  readonly rateTableVersion: string;
}): ReactElement {
  const rows = buildUnifiedFamilyRows(spend, agent);
  const wlText = WORKLOAD_ORDER.map((w) => `${WORKLOAD_LABELS[w]} $${spend.byWorkload[w].estimatedUsd.toFixed(2)}`).join(" · ");
  return (
    <section className="card">
      <div className="card-header"><span className="card-title">Unified Model Family Spend ({OPS_WINDOW_LABELS[windowKey]})</span><span className="card-meta">Estimated API-Equivalent $ ({rateTableVersion} · not GCP billing)</span></div>
      <div className="qtable-wrap">
        <table className="qtable compact-mobile">
          <thead><tr><th className="col-pin">Family</th><th className="r">Calls</th><th className="r">Tokens</th><th className="r">Cached</th><th className="r">Est. API $</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.family}>
                <td className="col-pin"><div className="model-cell"><strong className="mono">{r.family}</strong>{r.models.length > 0 && <span className="model-sub mono">{r.models.join(", ")}</span>}</div></td>
                <td className="r mono">{r.runs}</td><td className="r mono">{formatOpsTokens(r.totalTokens)}</td>
                <td className="r mono">{formatOpsTokens(r.cacheReadTokens)}</td><td className="r mono">${r.estimatedUsd.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="scope-note">Workloads ({OPS_WINDOW_LABELS[windowKey]}): {wlText}{quota.available && quota.geminiWeeklyUsedPct !== null ? ` · Gemini Weekly ${quota.geminiWeeklyUsedPct.toFixed(1)}%` : ""}</div>
    </section>
  );
}

function CoreWorkflowsCard({
  workflows,
  selectedKey,
  onSelectWorkflow,
}: {
  readonly workflows: readonly OpsWorkflowHealthItem[];
  readonly selectedKey: string;
  readonly onSelectWorkflow: (wf: OpsWorkflowHealthItem) => void;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-header"><span className="card-title">Core Workflows ({workflows.length})</span><span className="card-meta">Tap row for inspector</span></div>
      <div className="op-list">
        {workflows.map((wf) => (
          <button key={wf.workflowFile} type="button" className={`op-row ${selectedKey === wf.workflowFile ? "selected" : ""}`} data-workflow-row={wf.workflowFile} onClick={() => onSelectWorkflow(wf)}>
            <div className="op-row-main">
              <span className="op-row-title"><span className="trunc">{wf.name}</span></span>
              <span className="op-row-sub">{wf.workflowFile} · {wf.passRatePct !== null ? `${wf.passRatePct.toFixed(0)}% pass` : "n/a"} · {formatOpsDuration(wf.latestDurationSeconds)}</span>
            </div>
            <div className="op-row-right"><span className={conclusionPillClass(wf.latestConclusion, wf.latestStatus)}>{wf.available ? (wf.latestConclusion ?? wf.latestStatus ?? "none") : "unavailable"}</span></div>
          </button>
        ))}
      </div>
    </section>
  );
}

function RecentDeploysCard({ deploys, selectedKey, onSelectDeploy }: { readonly deploys: readonly OpsWorkflowRunItem[]; readonly selectedKey: string; readonly onSelectDeploy: (run: OpsWorkflowRunItem) => void }): ReactElement | null {
  if (deploys.length === 0) return null;
  return (
    <section className="card">
      <div className="card-header"><span className="card-title">Recent Auto-Deploys</span><span className="card-meta">deploy.yml</span></div>
      <div className="op-list">
        {deploys.slice(0, 6).map((run) => (
          <button key={run.runId} type="button" className={`op-row ${selectedKey === `deploy:${run.runId}` ? "selected" : ""}`} data-deploy-row={run.runId} onClick={() => onSelectDeploy(run)}>
            <div className="op-row-main">
              <span className="op-row-title"><span className="mono">#{run.runId}</span><span>{run.event}</span></span>
              <span className="op-row-sub">{formatUtcIso(run.createdAt)} · {formatOpsDuration(run.durationSeconds)}</span>
            </div>
            <div className="op-row-right"><span className={conclusionPillClass(run.conclusion, run.status)}>{run.conclusion ?? run.status}</span></div>
          </button>
        ))}
      </div>
    </section>
  );
}

function DeployInspectorBody({ run, timeZone }: { readonly run: OpsWorkflowRunItem; readonly timeZone?: string }): ReactElement {
  return (
    <div className="insp-section">
      <div className="insp-row-head"><strong className="mono">Deploy Run #{run.runId}</strong><span className={conclusionPillClass(run.conclusion, run.status)}>{run.conclusion ?? run.status}</span></div>
      <div className="insp-kv-grid insp-block-gap">
        <div className="insp-kv"><div className="insp-k">Event</div><div className="insp-v">{run.event}</div></div>
        <div className="insp-kv"><div className="insp-k">Duration</div><div className="insp-v">{formatOpsDuration(run.durationSeconds)}</div></div>
      </div>
      <div className="insp-meta-line">Started UTC: {formatUtcIso(run.createdAt)} ({formatLocalDateTime(run.createdAt, timeZone)})</div>
      {run.htmlUrl && <p className="insp-prose"><a className="ext-link" href={run.htmlUrl} target="_blank" rel="noreferrer">View GitHub Actions run →</a></p>}
    </div>
  );
}

function WorkflowInspectorBody({ wf, timeZone }: { readonly wf: OpsWorkflowHealthItem; readonly timeZone?: string }): ReactElement {
  return (
    <div className="insp-section">
      <div className="insp-row-head"><strong>{wf.name}</strong><span className={conclusionPillClass(wf.latestConclusion, wf.latestStatus)}>{wf.available ? (wf.latestConclusion ?? wf.latestStatus ?? "none") : "unavailable"}</span></div>
      <div className="insp-meta-line">{wf.workflowFile}</div>
      <div className="insp-kv-grid insp-block-gap">
        <div className="insp-kv"><div className="insp-k">Pass Rate</div><div className="insp-v">{wf.passRatePct !== null ? `${wf.passRatePct.toFixed(1)}%` : "—"}</div></div>
        <div className="insp-kv"><div className="insp-k">Runs Sampled</div><div className="insp-v">{wf.runsCount}</div></div>
        <div className="insp-kv"><div className="insp-k">Last Duration</div><div className="insp-v">{formatOpsDuration(wf.latestDurationSeconds)}</div></div>
        <div className="insp-kv"><div className="insp-k">Last Run</div><div className="insp-v">{wf.latestRunAt ? formatLocalDateTime(wf.latestRunAt, timeZone) : "—"}</div></div>
      </div>
      {wf.htmlUrl && <p className="insp-prose"><a className="ext-link" href={wf.htmlUrl} target="_blank" rel="noreferrer">Open latest workflow run →</a></p>}
      <p className="insp-prose">Public summaries omit raw agent prompts, outputs, and host resource telemetry.</p>
    </div>
  );
}

function OpsInspectorBody({ selection, timeZone }: { readonly selection: OpsInspectSelection | null; readonly timeZone?: string }): ReactElement {
  if (!selection) return <div className="insp-section"><p className="meta">Select any workflow or deploy run to inspect details.</p></div>;
  return selection.kind === "deploy" ? <DeployInspectorBody run={selection.run} timeZone={timeZone} /> : <WorkflowInspectorBody wf={selection.wf} timeZone={timeZone} />;
}

function BuildHistoryTable({ recent, timeZone }: { readonly recent: readonly HistoryPoint[]; readonly timeZone?: string }): ReactElement | null {
  if (recent.length === 0) return null;
  return (
    <div className="qtable-wrap insp-block-gap">
      <table className="qtable">
        <thead><tr><th>Timestamp</th><th>Commit</th><th>Trigger</th><th>App</th></tr></thead>
        <tbody>
          {recent.map((pt) => (
            <tr key={pt.pointId}>
              <td className="mono" title={pt.timestamp}>{formatLocalDateTime(pt.timestamp, timeZone)}</td>
              <td className="mono">{String(pt.metrics.gitShortSha ?? "—")}</td>
              <td>{String(pt.metrics.trigger ?? "—")}</td>
              <td className="mono">{String(pt.metrics.appVersion ?? "—")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BuildHistoryDrawer({ manifest, overviewHistory, timeZone }: { readonly manifest: SiteManifest; readonly overviewHistory: readonly HistoryPoint[]; readonly timeZone?: string }): ReactElement {
  const recent = [...overviewHistory].reverse().slice(0, 15);
  return (
    <details className="tier3">
      <summary><span>Recent Build History &amp; Commit Metadata</span><span className="tier3-meta mono">{manifest.gitShortSha} · {manifest.trigger} · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        <div className="insp-kv-grid">
          <div className="insp-kv"><div className="insp-k">Git Commit</div><div className="insp-v" title={manifest.gitSha}>{manifest.gitShortSha}</div></div>
          <div className="insp-kv"><div className="insp-k">Trigger / App</div><div className="insp-v">{manifest.trigger} · {manifest.appVersion}</div></div>
          <div className="insp-kv"><div className="insp-k">Commit Time</div><div className="insp-v">{formatLocalDateTime(manifest.gitCommitTime, timeZone)}</div></div>
          <div className="insp-kv"><div className="insp-k">Bundle Built</div><div className="insp-v">{formatLocalDateTime(manifest.generatedAt, timeZone)}</div></div>
        </div>
        <BuildHistoryTable recent={recent} timeZone={timeZone} />
      </div>
    </details>
  );
}

function RecentAgentRunsDrawer({ data, timeZone }: { readonly data: OpsHarnessPayload; readonly timeZone?: string }): ReactElement {
  const runs = data.agentThroughput.recentRuns;
  return (
    <details className="tier3">
      <summary><span>Recent Agent Runs ({runs.length})</span><span className="tier3-meta mono">Sanitized metadata only · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        {runs.length === 0 ? <p className="meta">No recent agent runs recorded.</p> : (
          <div className="qtable-wrap">
            <table className="qtable">
              <thead><tr><th>Time</th><th>Kind</th><th>Thread</th><th>Model</th><th>Status</th><th className="r">Dur</th><th className="r">Est. $</th></tr></thead>
              <tbody>
                {runs.map((run, idx) => (
                  <tr key={`${run.timestamp}-${run.kind}-${run.number}-${idx}`}>
                    <td className="mono" title={formatUtcIso(run.timestamp)}>{formatLocalDateTime(run.timestamp, timeZone)}</td>
                    <td className="mono">{run.kind}</td>
                    <td className="mono"><a className="ext-link" href={`https://github.com/${data.repository}/${run.kind === "issue" ? "issues" : "pull"}/${run.number}`} target="_blank" rel="noreferrer">#{run.number}</a></td>
                    <td className="mono">{run.model}</td>
                    <td><span className={conclusionPillClass(null, run.status)}>{run.status}</span></td>
                    <td className="r mono">{formatOpsDuration(run.durationSeconds)}</td><td className="r mono">${run.estimatedUsd.toFixed(2)}</td>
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

function TriageAlertStrip({ alertCount, onOpenTriage }: { readonly alertCount: number; readonly onOpenTriage: () => void }): ReactElement | null {
  if (alertCount <= 0) return null;
  return (
    <div className="desktop-only" data-desktop-triage-strip="1">
      <div className="triage-strip-banner">
        <span>▲ {alertCount} active cross-domain alert{alertCount === 1 ? "" : "s"}</span>
        <button type="button" className="contrib-jump nowrap-inline" onClick={onOpenTriage}>Open Triage Stream →</button>
      </div>
    </div>
  );
}

export function OpsSpendPanel({
  data,
  manifest,
  overviewHistory,
  health,
  windowKey,
  selectedWf,
  timeZone,
  onSelectWf,
  onOpenTriage,
  onScrubLockChange,
}: {
  readonly data: OpsHarnessPayload;
  readonly manifest: SiteManifest;
  readonly overviewHistory: readonly HistoryPoint[];
  readonly health: SystemHealthSummary;
  readonly windowKey: OpsWindowKey;
  readonly selectedWf: string;
  readonly timeZone?: string;
  readonly onSelectWf: (wf: string) => void;
  readonly onOpenTriage: () => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [deployInspect, setDeployInspect] = useState<OpsWorkflowRunItem | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const activeWf = data.workflowHealth.find((w) => w.workflowFile === selectedWf) ?? data.workflowHealth[0] ?? null;
  const selection: OpsInspectSelection | null = deployInspect ? { kind: "deploy", run: deployInspect } : activeWf ? { kind: "workflow", wf: activeWf } : null;
  const selKey = deployInspect ? `deploy:${deployInspect.runId}` : (activeWf?.workflowFile ?? "");
  return (
    <div className="stack">
      <TriageAlertStrip alertCount={health.activeAlertCount} onOpenTriage={onOpenTriage} />
      <OpsKpiGrid data={data} windowKey={windowKey} />
      <SyncedOpsTrendCharts days={data.agentThroughput.dailyTrend30d} onScrubLockChange={onScrubLockChange} />
      <div className="bench-grid">
        <div className="bench-main">
          <CoreWorkflowsCard workflows={data.workflowHealth} selectedKey={selKey} onSelectWorkflow={(wf) => { setDeployInspect(null); onSelectWf(wf.workflowFile); setMobileOpen(true); }} />
          <RecentDeploysCard deploys={data.autoDeploy.recentDeploys} selectedKey={selKey} onSelectDeploy={(run) => { setDeployInspect(run); setMobileOpen(true); }} />
          <UnifiedModelFamilyCard spend={data.spendAndQuota.windows[windowKey]} agent={data.agentThroughput.windows[windowKey]} quota={data.spendAndQuota.quota} windowKey={windowKey} rateTableVersion={data.rateTableVersion} />
          <RecentAgentRunsDrawer data={data} timeZone={timeZone} />
          <BuildHistoryDrawer manifest={manifest} overviewHistory={overviewHistory} timeZone={timeZone} />
        </div>
        <InspectorShell title="Workflow & Deploy Inspector" mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)}>
          <OpsInspectorBody selection={selection} timeZone={timeZone} />
        </InspectorShell>
      </div>
    </div>
  );
}
