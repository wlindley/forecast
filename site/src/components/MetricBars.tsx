/**
 * Horizontal metric bar charts for per-package branch coverage and suite timings.
 *
 * User docs:
 *   Use `CoverageBars` to render per-package branch coverage bars with visual
 *   threshold tinting, and `SuiteSpeedBars` to show suite runtime breakdown.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. All colors come from `:root` CSS tokens.
 */
import type { ReactElement } from "react";
import type { PackageCoverageSummary, SuiteTiming } from "../data/types";

function barTone(pct: number): string {
  if (pct >= 80) return "bar-fill--ok";
  if (pct >= 60) return "bar-fill--warn";
  return "bar-fill--err";
}

export function CoverageBars({ packages }: { readonly packages: readonly PackageCoverageSummary[] }): ReactElement {
  if (packages.length === 0) return <p className="meta">No per-package branch coverage data available.</p>;
  return (
    <div className="bar-list">
      {packages.map((pkg) => (
        <div key={pkg.package} className="bar-row">
          <span className="mono bar-label">{pkg.package}</span>
          <div className="bar-track" aria-hidden="true">
            <div className={`bar-fill ${barTone(pkg.branchCoveragePct)}`} style={{ width: `${Math.min(100, pkg.branchCoveragePct)}%` }} />
          </div>
          <span className="mono bar-val">{pkg.branchCoveragePct.toFixed(1)}%</span>
          <span className="meta bar-detail">{pkg.coveredLines}/{pkg.totalLines}L · {pkg.coveredBranches}/{pkg.totalBranches}B</span>
        </div>
      ))}
    </div>
  );
}

export function SuiteSpeedBars({ suites }: { readonly suites: readonly SuiteTiming[] }): ReactElement {
  if (suites.length === 0) return <p className="meta">No suite runtime measurements recorded.</p>;
  const maxSec = Math.max(0.01, ...suites.map((s) => s.durationSeconds));
  const ordered = [...suites].sort((a, b) => b.durationSeconds - a.durationSeconds);
  return (
    <div className="bar-list">
      {ordered.map((suite) => {
        const widthPct = Math.max(2, (suite.durationSeconds / maxSec) * 100);
        return (
          <div key={suite.startDir} className="bar-row">
            <span className="mono bar-label">{suite.startDir}</span>
            <div className="bar-track" aria-hidden="true">
              <div className={`bar-fill ${suite.passed ? "bar-fill--accent" : "bar-fill--err"}`} style={{ width: `${widthPct}%` }} />
            </div>
            <span className="mono bar-val">{suite.durationSeconds.toFixed(2)}s</span>
            <span className="meta bar-detail">{suite.testsRun} tests · {suite.passed ? "pass" : "fail"}</span>
          </div>
        );
      })}
    </div>
  );
}
