/**
 * Presentational cards for the Ops & Harness page (`#/ops_harness`).
 *
 * User docs:
 *   Renders all 4 operational signal groups: Issue-Agent & Shepherd Throughput
 *   (with allowlisted Recent Runs), Unified Token Usage / Estimated
 *   API-Equivalent $ Spend & Quota Headroom, Auto-Deploy (`forecast-data`)
 *   Status, and Core Workflow Health.
 *
 * Maintainer docs:
 *   Depends on `./OpsHarnessTrendChart`, `./StatusBadge`, and
 *   `../data/{timeFormat,types}`. Never renders GCP billing, VM internals, or
 *   raw agent outputs/errors.
 */
import type { ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso } from "../data/timeFormat";
import type {
  OpsAgentThroughputPayload,
  OpsAutoDeployPayload,
  OpsModelFamily,
  OpsSpendAndQuotaPayload,
  OpsWindowKey,
  OpsWorkflowHealthItem,
  OpsWorkloadKey,
  SectionStatus,
} from "../data/types";
import { OpsHarnessTrendSection } from "./OpsHarnessTrendChart";
import { StatusBadge } from "./StatusBadge";

const WINDOW_LABELS: Readonly<Record<OpsWindowKey, string>> = { "7d": "7d", "30d": "30d", mtd: "MTD" };
const WORKLOAD_LABELS: Readonly<Record<OpsWorkloadKey, string>> = {
  issue_agent: "Issue Agent",
  shepherd: "PR Shepherd",
  code_review: "Code Review",
};
const FAMILY_ORDER: readonly OpsModelFamily[] = ["opus", "sonnet", "haiku", "gemini", "other"];
const WORKLOAD_ORDER: readonly OpsWorkloadKey[] = ["issue_agent", "shepherd", "code_review"];

function formatDuration(seconds: number | null): string {
  if (seconds === null) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function conclusionPill(conclusion: string | null, status: string | null): string {
  if (conclusion === "success" || status === "ok") return "pill pill--ok";
  if (conclusion === "failure" || conclusion === "timed_out" || status === "error") return "pill pill--err";
  if (conclusion === "cancelled" || status === "in_progress" || status === "queued") return "pill pill--warn";
  return "pill";
}

function quotaTone(pct: number): string {
  if (pct >= 80) return "bar-fill--err";
  if (pct >= 60) return "bar-fill--warn";
  return "bar-fill--ok";
}

function threadUrl(repository: string, kind: string, num: number): string {
  return `https://github.com/${repository}/${kind === "issue" ? "issues" : "pull"}/${num}`;
}

export function AgentThroughputCard({
  title,
  status,
  summary,
  repository,
  throughput,
  windowKey,
  onWindowChange,
  timeZone,
}: {
  readonly title: string;
  readonly status: SectionStatus;
  readonly summary: string;
  readonly repository: string;
  readonly throughput: OpsAgentThroughputPayload;
  readonly windowKey: OpsWindowKey;
  readonly onWindowChange: (key: OpsWindowKey) => void;
  readonly timeZone?: string;
}): ReactElement {
  const win = throughput.windows[windowKey];
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title} — Issue-Agent &amp; Shepherd Throughput</h2>
          <p className="meta">{summary}</p>
        </div>
        <div className="topbar-meta">
          <div className="segmented" role="group" aria-label="Time window">
            {(["7d", "30d", "mtd"] as const).map((k) => (
              <button
                key={k}
                type="button"
                className={`seg-btn ${k === windowKey ? "seg-btn--active" : ""}`}
                aria-pressed={k === windowKey}
                onClick={() => onWindowChange(k)}
              >
                {WINDOW_LABELS[k]}
              </button>
            ))}
          </div>
          <StatusBadge status={status} />
        </div>
      </div>

      <div className="kpi-grid" style={{ marginBottom: "0.85rem" }}>
        <div className="pincer-tile">
          <div className="kpi-label">Runs ({WINDOW_LABELS[windowKey]})</div>
          <div className="kpi-value mono">{win.totalRuns}</div>
          <p className="meta">
            issue {win.byKind.issue} · pr {win.byKind.pr} · shepherd {win.byKind.shepherd}
          </p>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Success Rate</div>
          <div className="kpi-value mono">
            {win.successRatePct === null ? "—" : `${win.successRatePct.toFixed(1)}%`}
          </div>
          <p className="meta">{win.okRuns} ok · {win.errorRuns} error</p>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Duration (p50 / p95)</div>
          <div className="kpi-value mono">
            {formatDuration(win.medianDurationSeconds)} / {formatDuration(win.p95DurationSeconds)}
          </div>
          <p className="meta">Wall-clock run duration</p>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Fallback Rate</div>
          <div className="kpi-value mono">
            {win.fallbackRatePct === null ? "—" : `${win.fallbackRatePct.toFixed(1)}%`}
          </div>
          <p className="meta">{win.fallbackRuns} / {win.llmRuns} LLM runs</p>
        </div>
      </div>

      <OpsHarnessTrendSection days={throughput.dailyTrend30d} />

      {win.modelSplit.length > 0 && (
        <div className="table-wrap" style={{ marginBottom: "0.85rem" }}>
          <table>
            <thead>
              <tr>
                <th>Model ({WINDOW_LABELS[windowKey]})</th>
                <th>Family</th>
                <th>Runs (ok)</th>
                <th>Tokens</th>
                <th>Est. API-Equiv. $</th>
              </tr>
            </thead>
            <tbody>
              {win.modelSplit.map((m) => (
                <tr key={m.model}>
                  <td className="mono">{m.model}</td>
                  <td className="mono">{m.modelFamily}</td>
                  <td className="mono">{m.runs} ({m.okRuns})</td>
                  <td className="mono">{formatTokens(m.totalTokens)}</td>
                  <td className="mono">${m.estimatedUsd.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card-head" style={{ marginTop: "0.5rem" }}>
        <h2>Recent Runs</h2>
        <span className="meta">Allowlisted metadata only (no raw outputs or error text)</span>
      </div>
      {throughput.recentRuns.length === 0 ? (
        <p className="meta">No recent agent or shepherd runs recorded.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Kind</th>
                <th>Thread</th>
                <th>Model</th>
                <th>Status</th>
                <th>Duration</th>
                <th>Tokens</th>
                <th>Est. $</th>
              </tr>
            </thead>
            <tbody>
              {throughput.recentRuns.map((run, idx) => (
                <tr key={`${run.timestamp}-${run.kind}-${run.number}-${idx}`}>
                  <td className="mono" title={formatUtcIso(run.timestamp)}>
                    {formatLocalDateTime(run.timestamp, timeZone)}
                  </td>
                  <td className="mono">{run.kind}{run.action ? ` (${run.action})` : ""}</td>
                  <td className="mono">
                    <a href={threadUrl(repository, run.kind, run.number)} target="_blank" rel="noreferrer">
                      #{run.number}
                    </a>
                  </td>
                  <td className="mono">{run.model}</td>
                  <td><span className={conclusionPill(null, run.status)}>{run.status}</span></td>
                  <td className="mono">{formatDuration(run.durationSeconds)}</td>
                  <td className="mono">{formatTokens(run.totalTokens)}</td>
                  <td className="mono">${run.estimatedUsd.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function SpendAndQuotaCard({
  spendAndQuota,
  windowKey,
  rateTableVersion,
}: {
  readonly spendAndQuota: OpsSpendAndQuotaPayload;
  readonly windowKey: OpsWindowKey;
  readonly rateTableVersion: string;
}): ReactElement {
  const active = spendAndQuota.windows[windowKey];
  const quota = spendAndQuota.quota;
  const quotaRows = [
    { label: "Claude Weekly Quota", pct: quota.claudeWeeklyUsedPct },
    { label: "Claude 5-Hour Quota", pct: quota.claudeFiveHourUsedPct },
    { label: "Gemini Weekly Quota", pct: quota.geminiWeeklyUsedPct },
    { label: "Gemini 5-Hour Quota", pct: quota.geminiFiveHourUsedPct },
  ];

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Unified Token Usage, Estimated API-Equivalent $ &amp; Quota Headroom</h2>
          <p className="meta">
            Estimated API-Equivalent USD (rate table {rateTableVersion}) across subscription-quota workloads — not GCP billing.
          </p>
        </div>
        <span className="pill pill--accent">Estimated API-Equivalent $</span>
      </div>

      <div className="kpi-grid" style={{ marginBottom: "0.85rem" }}>
        {(["7d", "30d", "mtd"] as const).map((k) => (
          <div key={k} className="pincer-tile">
            <div className="kpi-label">{WINDOW_LABELS[k]} Est. API-Equiv. $</div>
            <div className="kpi-value mono">${spendAndQuota.windows[k].estimatedUsd.toFixed(2)}</div>
            <p className="meta mono">
              {formatTokens(spendAndQuota.windows[k].totalTokens)} tokens
              ({formatTokens(spendAndQuota.windows[k].cacheReadTokens)} cached)
            </p>
          </div>
        ))}
      </div>

      <div className="trend-grid">
        <div className="trend-card">
          <div className="trend-head">
            <span className="kpi-label">By Workload ({WINDOW_LABELS[windowKey]})</span>
            <span className="mono">${active.estimatedUsd.toFixed(2)}</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Workload</th>
                  <th>Calls</th>
                  <th>Tokens</th>
                  <th>Est. $</th>
                </tr>
              </thead>
              <tbody>
                {WORKLOAD_ORDER.map((wl) => {
                  const b = active.byWorkload[wl];
                  return (
                    <tr key={wl}>
                      <td>{WORKLOAD_LABELS[wl]}</td>
                      <td className="mono">{b.runs}</td>
                      <td className="mono">{formatTokens(b.totalTokens)}</td>
                      <td className="mono">${b.estimatedUsd.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="trend-card">
          <div className="trend-head">
            <span className="kpi-label">By Model Family ({WINDOW_LABELS[windowKey]})</span>
            <span className="mono">{formatTokens(active.totalTokens)}</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Family</th>
                  <th>Calls</th>
                  <th>Tokens</th>
                  <th>Est. $</th>
                </tr>
              </thead>
              <tbody>
                {FAMILY_ORDER.map((fam) => {
                  const b = active.byModelFamily[fam];
                  return (
                    <tr key={fam}>
                      <td className="mono">{fam}</td>
                      <td className="mono">{b.runs}</td>
                      <td className="mono">{formatTokens(b.totalTokens)}</td>
                      <td className="mono">${b.estimatedUsd.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="trend-card">
        <div className="trend-head">
          <span className="kpi-label">Live Account Quota Utilization (`agy usage --json`)</span>
          <span className="meta">{quota.available ? "Live probe" : "Unavailable"}</span>
        </div>
        {!quota.available ? (
          <p className="meta">Quota probe unavailable at snapshot time.</p>
        ) : (
          <div className="bar-list">
            {quotaRows.map((row) => (
              <div key={row.label} className="bar-row">
                <span className="bar-label">{row.label}</span>
                <div className="bar-track" aria-hidden="true">
                  <div
                    className={`bar-fill ${row.pct === null ? "bar-fill--accent" : quotaTone(row.pct)}`}
                    style={{ width: `${row.pct === null ? 0 : Math.max(0, Math.min(100, row.pct))}%` }}
                  />
                </div>
                <span className="bar-val mono">{row.pct === null ? "—" : `${row.pct.toFixed(1)}%`}</span>
                <span className="bar-detail meta">used</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

export function AutoDeployCard({
  autoDeploy,
  timeZone,
}: {
  readonly autoDeploy: OpsAutoDeployPayload;
  readonly timeZone?: string;
}): ReactElement {
  const rel = autoDeploy.release;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Auto-Deploy (`forecast-data`) Status</h2>
        <span className="meta">Live release + recent `deploy.yml` runs</span>
      </div>
      <div className="kpi-grid" style={{ marginBottom: "0.85rem" }}>
        <div className="pincer-tile">
          <div className="kpi-label">Live Release</div>
          <div className="kpi-value mono">{rel.available && rel.shortSha ? rel.shortSha : "Unavailable"}</div>
          <p className="meta mono">{rel.releaseId ?? "release.json not present"}</p>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Deployed At</div>
          <div className="kpi-value mono" title={rel.deployedAtUtc ? formatUtcIso(rel.deployedAtUtc) : undefined}>
            {rel.deployedAtUtc ? formatLocalDateTime(rel.deployedAtUtc, timeZone) : "—"}
          </div>
          <p className="meta">{rel.unitCount} managed systemd units</p>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">30d Deploy Pass Rate</div>
          <div className="kpi-value mono">
            {autoDeploy.passRate30dPct === null ? "—" : `${autoDeploy.passRate30dPct.toFixed(1)}%`}
          </div>
          <p className="meta">
            {autoDeploy.actionsAvailable ? `${autoDeploy.failureCount30d} failure(s)` : "Actions API unavailable"}
          </p>
        </div>
      </div>

      {autoDeploy.recentDeploys.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Conclusion</th>
                <th>Event</th>
                <th>Started</th>
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              {autoDeploy.recentDeploys.map((r) => (
                <tr key={r.runId}>
                  <td className="mono">
                    {r.htmlUrl ? (
                      <a href={r.htmlUrl} target="_blank" rel="noreferrer">#{r.runId}</a>
                    ) : `#${r.runId}`}
                  </td>
                  <td><span className={conclusionPill(r.conclusion, r.status)}>{r.conclusion ?? r.status}</span></td>
                  <td className="mono">{r.event}</td>
                  <td className="mono" title={formatUtcIso(r.createdAt)}>
                    {formatLocalDateTime(r.createdAt, timeZone)}
                  </td>
                  <td className="mono">{formatDuration(r.durationSeconds)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function WorkflowHealthCard({
  workflows,
  timeZone,
}: {
  readonly workflows: readonly OpsWorkflowHealthItem[];
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Core Workflow Health</h2>
        <span className="meta">Recent pass rates and latest run outcomes</span>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Workflow</th>
              <th>Latest Outcome</th>
              <th>Pass Rate</th>
              <th>Runs Sampled</th>
              <th>Last Run</th>
              <th>Duration</th>
            </tr>
          </thead>
          <tbody>
            {workflows.map((wf) => (
              <tr key={wf.workflowFile}>
                <td>
                  <strong>{wf.name}</strong>{" "}
                  <span className="mono meta">({wf.workflowFile})</span>
                </td>
                <td>
                  {wf.available ? (
                    <span className={conclusionPill(wf.latestConclusion, wf.latestStatus)}>
                      {wf.latestConclusion ?? wf.latestStatus ?? "none"}
                    </span>
                  ) : (
                    <span className="pill">unavailable</span>
                  )}
                </td>
                <td className="mono">{wf.passRatePct === null ? "—" : `${wf.passRatePct.toFixed(1)}%`}</td>
                <td className="mono">{wf.runsCount}</td>
                <td className="mono" title={wf.latestRunAt ? formatUtcIso(wf.latestRunAt) : undefined}>
                  {wf.latestRunAt ? (
                    wf.htmlUrl ? (
                      <a href={wf.htmlUrl} target="_blank" rel="noreferrer">
                        {formatLocalDateTime(wf.latestRunAt, timeZone)}
                      </a>
                    ) : formatLocalDateTime(wf.latestRunAt, timeZone)
                  ) : "—"}
                </td>
                <td className="mono">{formatDuration(wf.latestDurationSeconds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
