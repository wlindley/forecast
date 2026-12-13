/**
 * Hotspots table and Coverage/Speed/Commit-Hygiene cards for Code Quality.
 *
 * User docs:
 *   Renders the Top-15 Tornhill behavioral hotspots table (linking files to
 *   GitHub blobs at `evaluatedSha` and highlighting hot, weakly-tested files),
 *   plus per-package branch coverage, latest merge diff coverage, test suite
 *   runtimes, and rolling 7-day commit-size hygiene.
 *
 * Maintainer docs:
 *   Depends on `./MetricBars` and `../data/{timeFormat,types}`. All colors use
 *   `:root` CSS custom properties.
 */
import type { ReactElement } from "react";
import { formatLocalDateTime, formatLocalIsoDate } from "../data/timeFormat";
import type { CodeQualityPayload } from "../data/types";
import { CoverageBars, SuiteSpeedBars } from "./MetricBars";

export function githubBlobUrl(repo: string, sha: string, path: string, line?: number): string {
  return `https://github.com/${repo}/blob/${sha}/${path}${line ? `#L${line}` : ""}`;
}

export function formatRelativeAge(
  isoTarget: string | null | undefined,
  isoRef: string | null | undefined,
  timeZone?: string,
): string | null {
  if (!isoTarget) return null;
  const targetMs = Date.parse(isoTarget);
  const refMs = isoRef ? Date.parse(isoRef) : Number.NaN;
  if (!Number.isFinite(targetMs) || !Number.isFinite(refMs)) return formatLocalIsoDate(isoTarget, timeZone);
  const diffSec = Math.max(0, (refMs - targetMs) / 1000);
  if (diffSec < 3600) return "<1h ago";
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return `${Math.floor(diffSec / 86400)}d ago`;
}

export function HotspotsCard({
  data, timeZone,
}: {
  readonly data: CodeQualityPayload;
  readonly timeZone?: string;
}): ReactElement {
  const hs = data.hotspots;
  const refIso = data.mutation?.asOf ?? data.mutation?.snapshotGeneratedAt ?? null;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Top-15 Behavioral Hotspots</h2>
        <div className="topbar-meta">
          <span className="pill">{hs.windowDays.toFixed(0)}d window ({hs.halfLifeDays}d half-life)</span>
          {hs.isShallow && <span className="pill pill--warn">Shallow git checkout</span>}
        </div>
      </div>
      {hs.entries.length === 0 ? (
        <p className="meta">No recent production file revisions recorded in this window.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>File</th><th>Package</th><th>Weighted Revs</th><th>Rel. Churn</th><th>SLOC</th><th>Rank</th><th>Branch Cov</th><th>Mutation Score</th></tr>
            </thead>
            <tbody>
              {hs.entries.map((row) => {
                const age = formatRelativeAge(row.mutationEvaluatedAt, refIso, timeZone);
                const ageTitle = row.mutationEvaluatedAt
                  ? formatLocalDateTime(row.mutationEvaluatedAt, timeZone)
                  : undefined;
                return (
                  <tr key={row.path} className={row.weaklyTested ? "row--hot-weak" : undefined}>
                    <td className="mono">
                      <a className="ext-link" href={githubBlobUrl(data.repository, data.evaluatedSha, row.path)} target="_blank" rel="noreferrer">{row.path}</a>
                      {row.weaklyTested && <span className="badge badge--error" style={{ marginLeft: "0.45rem" }}>Hot &amp; weakly tested</span>}
                    </td>
                    <td className="mono">{row.package}</td>
                    <td className="mono">{row.weightedRevisions.toFixed(2)} ({row.revisions})</td>
                    <td className="mono">{row.relativeChurn.toFixed(2)}x</td>
                    <td className="mono">{row.sloc}</td>
                    <td className="mono">{row.hotspotRank.toFixed(2)}</td>
                    <td className="mono">{row.branchCoveragePct !== null ? `${row.branchCoveragePct.toFixed(1)}%` : "—"}</td>
                    <td className="mono">
                      {row.mutationScorePct !== null && row.mutationScorePct !== undefined ? (
                        <>
                          {row.mutationScorePct.toFixed(1)}%
                          {age && <span className="pill" title={ageTitle} style={{ marginLeft: "0.35rem" }}>{age}</span>}
                        </>
                      ) : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function CoverageSpeedHygieneSection({ data }: { readonly data: CodeQualityPayload }): ReactElement {
  const { coverage: cov, testSpeed: spd, commitHygiene: hyg } = data;
  const dc = cov.diffCoverage;
  return (
    <div className="split-grid">
      <section className="card">
        <div className="card-head"><h2>Branch &amp; Diff Coverage</h2><span className="pill">Report-only</span></div>
        {cov.available ? (
          <>
            <p className="meta" style={{ marginBottom: "0.6rem" }}>
              Overall: <strong className="mono">{cov.overallBranchCoveragePct !== null ? `${cov.overallBranchCoveragePct.toFixed(1)}%` : "—"}</strong> ({cov.coveredStatements}/{cov.totalStatements} stmts · {cov.coveredBranches}/{cov.totalBranches} branches)
            </p>
            <CoverageBars packages={cov.packages} />
          </>
        ) : <p className="meta">Unavailable — {cov.reason ?? "coverage not collected"}</p>}
        <div className="pincer-tile" style={{ marginTop: "0.75rem" }}>
          <div className="kpi-label">Latest {dc.isMergeCommit ? "Merge" : "Commit"} Diff Branch Coverage</div>
          {dc.available && dc.diffBranchCoveragePct !== null ? (
            <>
              <div className="kpi-value mono">{dc.diffBranchCoveragePct.toFixed(1)}% ({dc.commitShortSha})</div>
              <div className="meta">{dc.commitSubject} · {dc.coveredChangedLines}/{dc.changedExecutableLines}L · {dc.coveredChangedBranches}/{dc.changedBranches}B</div>
            </>
          ) : <div className="meta">Unavailable — {dc.reason ?? "no diff data"}</div>}
        </div>
      </section>
      <section className="card">
        <div className="card-head"><h2>Feedback-Loop Speed &amp; Commit Hygiene</h2><span className="pill">Report-only</span></div>
        {spd.available ? (
          <>
            <p className="meta" style={{ marginBottom: "0.6rem" }}>{spd.totalTests} tests in <strong className="mono">{spd.totalDurationSeconds.toFixed(2)}s</strong> ({spd.allPassed ? "all passed" : "failures present"})</p>
            <SuiteSpeedBars suites={spd.suites} />
          </>
        ) : <p className="meta">Test timings unavailable — {spd.reason ?? "skipped"}</p>}
        <div className="pincer-tile" style={{ marginTop: "0.75rem" }}>
          <div className="kpi-label">Rolling {hyg.windowDays}-Day Commit Size (&le;{hyg.limitLoc} LOC)</div>
          {hyg.commitCount > 0 ? (
            <>
              <div className="kpi-value mono">{hyg.pctUnderLimit?.toFixed(1)}% ({hyg.underLimitCount}/{hyg.commitCount})</div>
              <div className="meta">p90: {hyg.p90Loc} LOC · max: {hyg.maxLoc} LOC · excludes *.md &amp; lockfiles</div>
            </>
          ) : <div className="meta">No eligible code commits in the last {hyg.windowDays} days.</div>}
        </div>
      </section>
    </div>
  );
}
