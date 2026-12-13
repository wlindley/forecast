/**
 * Advisory nightly rotating Mutation Testing card for Code Quality.
 *
 * User docs:
 *   Displays weighted overall mutation score, rotating codebase progress bar,
 *   last nightly run telemetry, per-module scores sorted weakest-first, and
 *   collapsible surviving mutant lists linking to GitHub `#L<line>` permalinks.
 *
 * Maintainer docs:
 *   Depends on `./HotspotsAndCoverageCards` (`githubBlobUrl`, `formatRelativeAge`)
 *   and `../data/{timeFormat,types}`. All colors rely exclusively on `:root` CSS variables.
 */
import type { ReactElement } from "react";
import { formatLocalDateTime } from "../data/timeFormat";
import type { CodeQualityPayload, MutationStatus } from "../data/types";
import { formatRelativeAge, githubBlobUrl } from "./HotspotsAndCoverageCards";

function statusBadge(status: MutationStatus): { readonly label: string; readonly cls: string } {
  if (status === "ok") return { label: "Advisory", cls: "pill--ok" };
  if (status === "stale") return { label: "Stale", cls: "pill--warn" };
  if (status === "unavailable") return { label: "Unavailable", cls: "pill--err" };
  return { label: "Pending", cls: "" };
}

function progressTone(pct: number | null): string {
  if (pct === null) return "bar-fill--accent";
  if (pct >= 80) return "bar-fill--ok";
  if (pct >= 50) return "bar-fill--warn";
  return "bar-fill--err";
}

export function MutationTestingCard({
  data, timeZone,
}: {
  readonly data: CodeQualityPayload;
  readonly timeZone?: string;
}): ReactElement {
  const mut = data.mutation;
  const badge = statusBadge(mut?.status ?? "pending");
  const refIso = mut?.asOf ?? mut?.snapshotGeneratedAt ?? null;
  return (
    <section className="card" aria-label="Mutation Testing">
      <div className="card-head">
        <h2>Mutation Testing</h2>
        <div className="topbar-meta">
          {mut?.toolName && mut.toolVersion && (
            <span className="pill mono">{mut.toolName} {mut.toolVersion}</span>
          )}
          <span className={`pill ${badge.cls}`}>{badge.label}</span>
        </div>
      </div>
      {!mut || !mut.available ? (
        <p className="meta">{mut?.reason ?? "Awaiting first nightly mutation testing run."}</p>
      ) : (
        <>
          <div className="pincer-grid">
            <div className="pincer-tile">
              <div className="kpi-label">Weighted Mutation Score</div>
              <div className="kpi-value mono">{mut.overallMutationScorePct !== null ? `${mut.overallMutationScorePct.toFixed(1)}%` : "—"}</div>
              <div className="meta">{mut.totalKilled + mut.totalTimeout}/{mut.totalMutants} caught</div>
            </div>
            <div className="pincer-tile">
              <div className="kpi-label">Rotating Coverage</div>
              <div className="kpi-value mono">{mut.measuredModuleCount}/{mut.eligibleModuleCount}</div>
              <div className="bar-track" style={{ marginTop: "0.35rem" }}>
                <div className={`bar-fill ${progressTone(mut.coveragePct)}`} style={{ width: `${mut.coveragePct ?? 0}%` }} />
              </div>
              <div className="meta">{mut.coveragePct !== null ? `${mut.coveragePct.toFixed(1)}% of modules measured` : "n/a"}</div>
            </div>
            <div className="pincer-tile">
              <div className="kpi-label">Surviving Mutants</div>
              <div className="kpi-value mono">{mut.totalSurvived}</div>
              <div className="meta">{mut.totalKilled} killed · {mut.totalTimeout} timeout</div>
            </div>
            <div className="pincer-tile">
              <div className="kpi-label">Last Nightly Run</div>
              <div className="kpi-value mono">{mut.modulesEvaluatedNow} modules</div>
              <div className="meta">
                {mut.elapsedSeconds !== null ? `${mut.elapsedSeconds.toFixed(1)}s` : "n/a"}
                {mut.timeBudgetReached ? " · Budget reached" : ""}
              </div>
            </div>
          </div>
          {mut.modules.length === 0 ? (
            <p className="meta">No module mutation results recorded yet.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Module</th><th>Package</th><th>Score</th><th>Killed / Surv / TO</th><th>Age</th><th>Surviving Mutants</th></tr>
                </thead>
                <tbody>
                  {mut.modules.map((mod) => {
                    const age = formatRelativeAge(mod.evaluatedAt, refIso, timeZone);
                    const ageTitle = mod.evaluatedAt ? formatLocalDateTime(mod.evaluatedAt, timeZone) : undefined;
                    return (
                      <tr key={mod.path}>
                        <td className="mono">
                          <a className="ext-link" href={githubBlobUrl(data.repository, mod.evaluatedSha, mod.path)} target="_blank" rel="noreferrer">{mod.path}</a>
                        </td>
                        <td className="mono">{mod.package}</td>
                        <td className="mono">{mod.mutationScorePct !== null ? `${mod.mutationScorePct.toFixed(1)}%` : "—"}</td>
                        <td className="mono">{mod.killed} / {mod.survived} / {mod.timeout}</td>
                        <td className="mono">{age ? <span className="pill" title={ageTitle}>{age}</span> : "—"}</td>
                        <td className="summary-cell">
                          {mod.survivors.length === 0 ? (
                            <span className="meta">None</span>
                          ) : (
                            <details className="survivor-details">
                              <summary>{mod.survivors.length} shown ({mod.survived} total)</summary>
                              <ul className="survivor-list">
                                {mod.survivors.map((s, idx) => (
                                  <li key={`${s.line}:${s.operator}:${idx}`}>
                                    <a className="ext-link mono" href={githubBlobUrl(data.repository, mod.evaluatedSha, mod.path, s.line)} target="_blank" rel="noreferrer">
                                      L{s.line}
                                    </a>{" "}
                                    <span className="mono">{s.operator}</span>: <code className="mono">{s.summary}</code>
                                  </li>
                                ))}
                              </ul>
                            </details>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
