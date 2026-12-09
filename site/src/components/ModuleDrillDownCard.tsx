/**
 * Interactive module drill-down card pairing LLM anchor levels, deterministic proxies, and permalinks.
 *
 * User docs:
 *   Displays one evaluated module's D1–D4 ordinal anchor levels with behavioral anchor
 *   descriptions, paired deterministic proxies side-by-side, and top 3 grounded citations
 *   linked to exact GitHub blob line ranges at `module.evaluatedSha` so links never rot.
 *
 * Maintainer docs:
 *   Depends on `./CodeReviewViews` (`anchorPillClass`) and `../data/types`.
 */
import type { ReactElement } from "react";
import type {
  CodeReviewDimensionId,
  CodeReviewDimensionSummary,
  CodeReviewModule,
  CodeReviewProxies,
} from "../data/types";
import { anchorPillClass } from "./CodeReviewViews";

export function githubBlobRangeUrl(
  repo: string, sha: string, path: string, startLine: number, endLine?: number,
): string {
  const hash = endLine && endLine !== startLine ? `#L${startLine}-L${endLine}` : `#L${startLine}`;
  return `https://github.com/${repo}/blob/${sha}/${path}${hash}`;
}

function proxyChipsFor(dimId: CodeReviewDimensionId, p: CodeReviewProxies): readonly string[] {
  if (dimId === "d1_module_depth") {
    return [
      `Depth ratio: ${p.d1.depthRatio.toFixed(2)}`,
      `Public syms: ${p.d1.publicSymbolCount}`,
      `Pass-throughs: ${p.d1.passThroughCount}`,
      `Boundary viols: ${p.d1.boundaryViolationCount}`,
    ];
  }
  if (dimId === "d2_cohesion_stamina") {
    return [
      `SLOC: ${p.d2.sloc}`,
      `Hotspot rank: ${p.d2.hotspotRank.toFixed(2)}`,
      `Weighted revs: ${p.d2.weightedRevisions.toFixed(2)}`,
      `Rel churn: ${p.d2.relativeChurn.toFixed(2)}x`,
      `>30 SLOC fns: ${p.d2.overLimitFunctionCount}`,
    ];
  }
  if (dimId === "d3_test_discipline") {
    return [
      `Test: ${p.d3.testPath ?? "none"}`,
      `Tests: ${p.d3.testMethodCount}`,
      `Branch cov: ${p.d3.branchCoveragePct !== null ? `${p.d3.branchCoveragePct.toFixed(1)}%` : "n/a"}`,
      `Hygiene viols: ${p.d3.testHygieneViolationCount}`,
      `Zero-assert: ${p.d3.zeroAssertionTestCount}`,
      `Priv attr: ${p.d3.privateAttrAccessCount}`,
    ];
  }
  return [
    `Sig weight: ${p.d4.publicSignatureWeight}`,
    `Frozen DCs: ${p.d4.frozenDataclassCount}`,
    `Enums: ${p.d4.enumCount}`,
    `Typed public: ${(p.d4.typedPublicRatio * 100).toFixed(0)}%`,
    `Explicit __all__: ${p.d4.hasExplicitAll ? "yes" : "no"}`,
  ];
}

function anchorTextFor(dim: CodeReviewDimensionSummary, level: number | null): string {
  if (level === null) return "No matching test file found for this module (Call B skipped).";
  if (level === 1 || level === 3 || level === 5) return dim.anchorDescriptions[String(level)] ?? "";
  if (level === 2) return `Between Level 1 (${dim.anchorLabels["1"]}) and Level 3 (${dim.anchorLabels["3"]}).`;
  return `Between Level 3 (${dim.anchorLabels["3"]}) and Level 5 (${dim.anchorLabels["5"]}).`;
}

export function ModuleDrillDownCard({
  repository, module, dimensions,
}: {
  readonly repository: string;
  readonly module: CodeReviewModule;
  readonly dimensions: readonly CodeReviewDimensionSummary[];
}): ReactElement {
  return (
    <section className="card" aria-label="Module drill-down">
      <div className="card-head">
        <div>
          <h2 className="mono">{module.path}</h2>
          <p className="meta">
            Evaluated at <span className="mono">{module.evaluatedSha.slice(0, 7)}</span> by{" "}
            <span className="mono">{module.modelId}</span> · rubric v{module.rubricVersion}
          </p>
        </div>
        <span className="pill mono">Hotspot {module.hotspotRank.toFixed(2)} · {module.sloc} SLOC</span>
      </div>
      <div className="split-grid">
        {dimensions.map((dim) => {
          const score = module.scores[dim.id];
          return (
            <div key={dim.id} className="pincer-tile">
              <div className="card-head" style={{ marginBottom: "0.4rem" }}>
                <span className="kpi-label">{dim.shortLabel}</span>
                <span className={anchorPillClass(score.level)}>
                  {score.level !== null ? `${score.level}/5 · ${score.anchorLabel}` : score.anchorLabel}
                </span>
              </div>
              <p className="meta" style={{ marginBottom: "0.55rem" }}>{anchorTextFor(dim, score.level)}</p>
              <div className="pill-row" aria-label={`Deterministic proxies for ${dim.shortLabel}`}>
                {proxyChipsFor(dim.id, module.proxies).map((chip) => (
                  <span key={chip} className="pill mono">{chip}</span>
                ))}
              </div>
              {score.findings.length === 0 ? (
                <p className="meta">No cited findings recorded for this dimension.</p>
              ) : (
                <div className="finding-list">
                  {score.findings.map((f, idx) => (
                    <div key={`${f.path}:${f.startLine}-${f.endLine}-${idx}`} className="finding-item">
                      <div className="finding-head">
                        <span className={`pill ${f.polarity === "strength" ? "pill--ok" : "pill--warn"}`}>{f.polarity}</span>
                        <a
                          className="ext-link mono"
                          href={githubBlobRangeUrl(repository, module.evaluatedSha, f.path, f.startLine, f.endLine)}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {f.path}#L{f.startLine}{f.endLine !== f.startLine ? `-L${f.endLine}` : ""}
                        </a>
                      </div>
                      <p className="finding-claim">{f.claim}</p>
                      <pre className="finding-quote mono">{f.quote}</pre>
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
