/**
 * Default landing page showing build metadata, section health, and build log.
 *
 * User docs:
 *   Rendered at `#/` and `#/overview`. Displays live git commit SHA, deploy
 *   trigger, app version, all registered roadmap sections with clickable links,
 *   and recent build history persisted on the `status-data` branch.
 *
 * Maintainer docs:
 *   Depends on `../components/StatusBadge`, `../data/{timeFormat,types,validators}`,
 *   and `./pageProps`.
 */
import type { ReactElement } from "react";
import { StatusBadge } from "../components/StatusBadge";
import { formatLocalDateTime } from "../data/timeFormat";
import { CATEGORY_LABELS, type HistoryPoint, type ManifestEntry, type OverviewPayload } from "../data/types";
import { parseOverviewPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeOverviewPayload(payload: Readonly<Record<string, unknown>> | undefined): OverviewPayload | null {
  if (!payload) return null;
  try {
    return parseOverviewPayload(payload);
  } catch {
    return null;
  }
}

function BuildSummaryCards({
  manifest, repo, timeZone,
}: {
  readonly manifest: PageProps["manifest"];
  readonly repo: string;
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="kpi-grid" aria-label="Current build metadata">
      <div className="card">
        <div className="kpi-label">Repository</div>
        <div className="kpi-value">{repo}</div>
      </div>
      <div className="card">
        <div className="kpi-label">Commit</div>
        <div className="kpi-value mono" title={manifest.gitSha}>{manifest.gitShortSha}</div>
        <div className="meta" title={manifest.gitCommitTime}>
          {formatLocalDateTime(manifest.gitCommitTime, timeZone)}
        </div>
      </div>
      <div className="card">
        <div className="kpi-label">Deploy Trigger</div>
        <div className="kpi-value">{manifest.trigger}</div>
        <div className="meta">App {manifest.appVersion}</div>
      </div>
      <div className="card">
        <div className="kpi-label">Last Generated</div>
        <div className="kpi-value mono" title={manifest.generatedAt}>
          {formatLocalDateTime(manifest.generatedAt, timeZone)}
        </div>
      </div>
    </section>
  );
}

function SectionHealthTable({
  entries, modes, onNavigate, timeZone,
}: {
  readonly entries: readonly ManifestEntry[];
  readonly modes: ReadonlyMap<string, string>;
  readonly onNavigate: (sectionId: string) => void;
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Registered Sections</h2>
        <span className="meta">{entries.length} sections</span>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Section</th>
              <th>Category</th>
              <th>Source</th>
              <th>Status</th>
              <th>Updated</th>
              <th>Summary</th>
            </tr>
          </thead>
          <tbody>
            {entries.map((item) => (
              <tr key={item.id}>
                <td>
                  <button type="button" className="link-btn" onClick={() => onNavigate(item.id)}>
                    {item.title}
                  </button>
                </td>
                <td>{CATEGORY_LABELS[item.category]}</td>
                <td className="mono">{modes.get(item.id) ?? "—"}</td>
                <td><StatusBadge status={item.status} /></td>
                <td className="mono" title={item.updatedAt}>{formatLocalDateTime(item.updatedAt, timeZone)}</td>
                <td className="summary-cell">{item.summary}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function BuildHistoryCard({
  history, timeZone,
}: {
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  const recent = [...history].reverse().slice(0, 20);
  return (
    <section className="card">
      <div className="card-head">
        <h2>Recent Build History</h2>
        <span className="meta">{history.length} recorded builds</span>
      </div>
      {recent.length === 0 ? (
        <p className="meta">No historical build points recorded yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Commit</th>
                <th>Trigger</th>
                <th>App Version</th>
              </tr>
            </thead>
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
      )}
    </section>
  );
}

export function OverviewPage({ manifest, snapshot, onNavigate, timeZone }: PageProps): ReactElement {
  const overview = safeOverviewPayload(snapshot?.payload);
  const modes = new Map<string, string>((overview?.sections ?? []).map((s) => [s.id, s.mode]));
  return (
    <div className="stack">
      <BuildSummaryCards manifest={manifest} repo={overview?.repository ?? "wlindley/forecast"} timeZone={timeZone} />
      <SectionHealthTable entries={manifest.sections} modes={modes} onNavigate={onNavigate} timeZone={timeZone} />
      <BuildHistoryCard history={snapshot?.history ?? []} timeZone={timeZone} />
    </div>
  );
}
