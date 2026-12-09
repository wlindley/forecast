/**
 * Code Quality dashboard page displaying conformance, DAG, hotspots, and coverage.
 *
 * User docs:
 *   Rendered at `#/code_quality`. Displays 5 non-vanity engineering views:
 *   conformance/allowlist trends with tool-version markers, function-size vs.
 *   module-depth pincers, layer-band module DAG, Top-15 Tornhill hotspots,
 *   and branch/diff coverage, test suite speed, and commit-size hygiene.
 *
 * Maintainer docs:
 *   Depends on `../components/{HotspotsAndCoverageCards,ModuleDagView,QualityTrendChart,StatusBadge}`,
 *   `../data/{types,validators}`, and `./pageProps`.
 */
import type { ReactElement } from "react";
import { CoverageSpeedHygieneSection, HotspotsCard, githubBlobUrl } from "../components/HotspotsAndCoverageCards";
import { ModuleDagView } from "../components/ModuleDagView";
import { MutationTestingCard } from "../components/MutationTestingCard";
import { QualityTrendChart } from "../components/QualityTrendChart";
import { StatusBadge } from "../components/StatusBadge";
import type { CodeQualityPayload, HistoryPoint } from "../data/types";
import { parseCodeQualityPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safePayload(raw: Readonly<Record<string, unknown>> | undefined): CodeQualityPayload | null {
  if (!raw) return null;
  try { return parseCodeQualityPayload(raw); } catch { return null; }
}
const numMetric = (m: Readonly<Record<string, unknown>>, k: string): number | null =>
  typeof m[k] === "number" && Number.isFinite(m[k]) ? (m[k] as number) : null;

function ConformanceTrendsCard({ data, history }: { readonly data: CodeQualityPayload; readonly history: readonly HistoryPoint[] }): ReactElement {
  const c = data.conformance;
  const violationSum = (m: Readonly<Record<string, unknown>>): number | null => {
    const keys = ["cycleCount", "layerViolationCount", "deepImportCount", "thinEntrypointCount", "strayFakeCount", "fakeMissingBoundaryCount"];
    const vals = keys.map((k) => numMetric(m, k));
    return vals.every((v) => v !== null) ? vals.reduce((acc, v) => acc + (v ?? 0), 0) : null;
  };
  return (
    <section className="card">
      <div className="card-head">
        <h2>Conformance &amp; Allowlist Trends</h2>
        <span className="pill mono" title="Active tool/config version tag">{data.toolVersions.versionTag}</span>
      </div>
      <div className="trend-grid">
        <QualityTrendChart title="Allowlist Size" history={history} valueOf={(m) => numMetric(m, "allowlistSize")} />
        <QualityTrendChart title={`>${c.maxSlocLimit} SLOC Functions`} history={history} valueOf={(m) => numMetric(m, "overLimitFunctionCount")} />
        <QualityTrendChart title="Structural & Hygiene Violations" history={history} valueOf={violationSum} />
      </div>
      <div className="pill-row" aria-label="Violation counts by kind">
        {Object.entries(c.violationCounts).map(([kind, count]) => (
          <span key={kind} className={`pill mono ${count > 0 ? "pill--warn" : ""}`}>{kind}: {count}</span>
        ))}
      </div>
      {c.topOffenders.length === 0 ? (
        <p className="meta">Zero functions exceed the {c.maxSlocLimit} SLOC limit.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead><tr><th>Top &gt;{c.maxSlocLimit} SLOC Offender</th><th>Symbol</th><th>SLOC</th></tr></thead>
            <tbody>
              {c.topOffenders.map((off) => (
                <tr key={`${off.path}:${off.line}:${off.symbol}`}>
                  <td className="mono">
                    <a className="ext-link" href={githubBlobUrl(data.repository, data.evaluatedSha, off.path, off.line)} target="_blank" rel="noreferrer">
                      {off.path}:{off.line}
                    </a>
                  </td>
                  <td className="mono">{off.symbol}</td>
                  <td className="mono">{off.sloc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function DepthAndHygieneCard({ data }: { readonly data: CodeQualityPayload }): ReactElement {
  const { conformance: c } = data;
  const { moduleDepth: md, testHygiene: th } = c;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Function Size vs. Module Depth (Shallow-ification Defense)</h2>
        <span className="meta">{c.docs.documentedCount}/{c.docs.moduleCount} modules documented</span>
      </div>
      <div className="pincer-grid">
        <div className="pincer-tile"><div className="kpi-label">&gt;{c.maxSlocLimit} SLOC Tail</div><div className="kpi-value">{c.overLimitFunctionCount} / {c.totalFunctions}</div></div>
        <div className="pincer-tile"><div className="kpi-label">Pass-Through Functions</div><div className="kpi-value">{md.passThroughCount}</div></div>
        <div className="pincer-tile"><div className="kpi-label">Median Module Depth Ratio</div><div className="kpi-value">{md.medianDepthRatio.toFixed(2)}</div><div className="meta">LLOC / &Sigma;(1 + params)</div></div>
        <div className="pincer-tile"><div className="kpi-label">Allowlist Debt</div><div className="kpi-value">{c.allowlistSize}</div><div className="meta">{c.newViolationCount} new · {c.staleAllowlistCount} stale</div></div>
      </div>
      <div className="pill-row" aria-label="Test hygiene pincers">
        <span className={`pill ${th.mockUsageCount > 0 ? "pill--err" : "pill--ok"}`}>Mocks: {th.mockUsageCount}</span>
        <span className={`pill ${th.strayFakeCount > 0 ? "pill--warn" : "pill--ok"}`}>Stray fakes: {th.strayFakeCount}</span>
        <span className={`pill ${th.fakeMissingBoundaryCount > 0 ? "pill--warn" : "pill--ok"}`}>Unbounded fakes: {th.fakeMissingBoundaryCount}</span>
        <span className={`pill ${th.zeroAssertionTestCount > 0 ? "pill--warn" : ""}`}>Zero-assert tests: {th.zeroAssertionTestCount}</span>
        <span className={`pill ${th.privateAttrAccessCount > 0 ? "pill--warn" : ""}`}>Private attr accesses: {th.privateAttrAccessCount}</span>
      </div>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Package</th><th>Public Exports</th><th>Explicit __all__</th></tr></thead>
          <tbody>
            {md.packageExports.map((pe) => (
              <tr key={pe.package}><td className="mono">{pe.package}</td><td className="mono">{pe.publicExportCount}</td><td>{pe.hasExplicitAll ? "Yes" : "Implicit"}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function CodeQualityPage({ entry, snapshot }: PageProps): ReactElement {
  const data = safePayload(snapshot?.payload);
  if (!snapshot || !data) {
    return (
      <section className="card">
        <div className="card-head"><h2>{entry.title}</h2><StatusBadge status={entry.status} /></div>
        <p className="meta">{entry.summary || "Code quality payload unavailable."}</p>
      </section>
    );
  }
  return (
    <div className="stack">
      <ConformanceTrendsCard data={data} history={snapshot.history} />
      <DepthAndHygieneCard data={data} />
      <ModuleDagView dag={data.moduleDag} />
      <HotspotsCard data={data} />
      <CoverageSpeedHygieneSection data={data} />
      <MutationTestingCard data={data} />
    </div>
  );
}
