/**
 * Code Quality dashboard page displaying a severity-triaged summary and expandable detail drawers.
 *
 * User docs:
 *   Rendered at `#/code_quality`. Leads with an executive summary card (overall
 *   severity, 4 top-line KPIs, and severity-ranked active findings), followed
 *   by 6 collapsible `<details>` sections for hotspots, trends, module depth/hygiene,
 *   layer-band module DAG, coverage/speed/commits, and rotating mutation testing.
 *
 * Maintainer docs:
 *   Depends on `./codeQualitySummary`, `./pageProps`, `../data/{types,validators}`,
 *   and `../components/{HotspotsAndCoverageCards,ModuleDagView,MutationTestingCard,QualityTrendChart,StatusBadge}`.
 */
import type { ReactElement, ReactNode } from "react";
import { CoverageSpeedHygieneSection, HotspotsCard, githubBlobUrl } from "../components/HotspotsAndCoverageCards";
import { ModuleDagView } from "../components/ModuleDagView";
import { MutationTestingCard } from "../components/MutationTestingCard";
import { QualityTrendChart } from "../components/QualityTrendChart";
import { StatusBadge } from "../components/StatusBadge";
import type { CodeQualityPayload, HistoryPoint } from "../data/types";
import { parseCodeQualityPayload } from "../data/validators";
import {
  SEVERITY_META,
  classifyViolationKind,
  summarizeCodeQuality,
  type CodeQualitySummary,
  type FindingSeverity,
  type SectionSummary,
} from "./codeQualitySummary";
import type { PageProps } from "./pageProps";

function safePayload(raw: Readonly<Record<string, unknown>> | undefined): CodeQualityPayload | null {
  if (!raw) return null;
  try { return parseCodeQualityPayload(raw); } catch { return null; }
}
const numMetric = (m: Readonly<Record<string, unknown>>, k: string): number | null =>
  typeof m[k] === "number" && Number.isFinite(m[k]) ? (m[k] as number) : null;

function SeverityBadge({ severity }: { readonly severity: FindingSeverity }): ReactElement {
  const meta = SEVERITY_META[severity];
  return <span className={`badge ${meta.badgeClass}`}>{meta.label}</span>;
}

function ExpandableSection({
  id, title, summary, children,
}: {
  readonly id: string;
  readonly title: string;
  readonly summary: SectionSummary;
  readonly children: ReactNode;
}): ReactElement {
  return (
    <details className="accordion-card" data-section={id}>
      <summary className="accordion-summary">
        <span className="accordion-title-group">
          <span className="accordion-chevron" aria-hidden="true" />
          <span className="accordion-title">{title}</span>
          <SeverityBadge severity={summary.severity} />
        </span>
        <span className="meta mono">{summary.headline}</span>
      </summary>
      <div className="accordion-body">{children}</div>
    </details>
  );
}

function QualitySummaryCard({ data, summary }: { readonly data: CodeQualityPayload; readonly summary: CodeQualitySummary }): ReactElement {
  const { conformance: c, coverage: cov, hotspots: hs } = data;
  const weakHotspots = hs.entries.filter((e) => e.weaklyTested).length;
  const covLabel = cov.available && cov.overallBranchCoveragePct !== null ? `${cov.overallBranchCoveragePct.toFixed(1)}%` : "Unavailable";
  const diffLabel = cov.diffCoverage.available && cov.diffCoverage.diffBranchCoveragePct !== null
    ? `${cov.diffCoverage.diffBranchCoveragePct.toFixed(1)}% latest diff`
    : "diff n/a";
  return (
    <section className="card" aria-label="Code Quality Summary">
      <div className="card-head">
        <div className="topbar-meta">
          <h2>Code Quality Summary</h2>
          <SeverityBadge severity={summary.overallSeverity} />
        </div>
        <span className="pill mono" title="Active tool/config version tag">{data.toolVersions.versionTag}</span>
      </div>
      <div className="pincer-grid">
        <div className="pincer-tile">
          <div className="kpi-label">Conformance Gate</div>
          <div className="kpi-value">{c.passed ? "Passing" : "Failing"}</div>
          <div className="meta">{summary.counts.critical} critical · {summary.counts.warning} warning · {c.allowlistSize} allowlisted</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Behavioral Hotspots</div>
          <div className="kpi-value">{weakHotspots} hot &amp; weak</div>
          <div className="meta">of {hs.entries.length} tracked ({hs.windowDays.toFixed(0)}d window)</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Branch Coverage</div>
          <div className="kpi-value mono">{covLabel}</div>
          <div className="meta">{diffLabel} · report-only</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Size &amp; Module Depth</div>
          <div className="kpi-value">{c.overLimitFunctionCount} &gt;{c.maxSlocLimit} SLOC</div>
          <div className="meta">depth {c.moduleDepth.medianDepthRatio.toFixed(2)} · {c.moduleDepth.passThroughCount} pass-throughs</div>
        </div>
      </div>
      {summary.findings.length === 0 ? (
        <p className="meta">No active findings — all deterministic checks are healthy.</p>
      ) : (
        <div className="finding-list" aria-label="Active findings by severity">
          {summary.findings.map((f) => (
            <div key={f.id} className="severity-row">
              <SeverityBadge severity={f.severity} />
              <strong>{f.label}</strong>
              <span className="pill mono">{f.metric ?? f.count}</span>
              <span className="meta">{f.detail}</span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function ConformanceTrendsBody({
  data, history, timeZone,
}: {
  readonly data: CodeQualityPayload;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  const c = data.conformance;
  const violationSum = (m: Readonly<Record<string, unknown>>): number | null => {
    const keys = ["cycleCount", "layerViolationCount", "deepImportCount", "thinEntrypointCount", "strayFakeCount", "fakeMissingBoundaryCount"];
    const vals = keys.map((k) => numMetric(m, k));
    return vals.every((v) => v !== null) ? vals.reduce((acc, v) => acc + (v ?? 0), 0) : null;
  };
  return (
    <>
      <div className="trend-grid">
        <QualityTrendChart title="Allowlist Size" history={history} valueOf={(m) => numMetric(m, "allowlistSize")} timeZone={timeZone} />
        <QualityTrendChart title={`>${c.maxSlocLimit} SLOC Functions`} history={history} valueOf={(m) => numMetric(m, "overLimitFunctionCount")} timeZone={timeZone} />
        <QualityTrendChart title="Structural & Hygiene Violations" history={history} valueOf={violationSum} timeZone={timeZone} />
      </div>
      <div className="pill-row" aria-label="Violation counts by kind">
        {Object.entries(c.violationCounts).map(([kind, count]) => {
          const info = classifyViolationKind(kind);
          const cls = count > 0 ? SEVERITY_META[info.severity].pillClass : "pill--ok";
          return <span key={kind} className={`pill mono ${cls}`} title={info.detail}>{info.label}: {count}</span>;
        })}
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
    </>
  );
}

function DepthAndHygieneBody({ data }: { readonly data: CodeQualityPayload }): ReactElement {
  const { conformance: c } = data;
  const { moduleDepth: md, testHygiene: th } = c;
  return (
    <>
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
        <span className={`pill ${th.zeroAssertionTestCount > 0 ? "pill--accent" : "pill--ok"}`}>Zero-assert tests: {th.zeroAssertionTestCount}</span>
        <span className={`pill ${th.privateAttrAccessCount > 0 ? "pill--accent" : "pill--ok"}`}>Private attr accesses: {th.privateAttrAccessCount}</span>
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
    </>
  );
}

export function CodeQualityPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safePayload(snapshot?.payload);
  if (!snapshot || !data) {
    return (
      <section className="card">
        <div className="card-head"><h2>{entry.title}</h2><StatusBadge status={entry.status} /></div>
        <p className="meta">{entry.summary || "Code quality payload unavailable."}</p>
      </section>
    );
  }
  const summary = summarizeCodeQuality(data);
  return (
    <div className="stack">
      <QualitySummaryCard data={data} summary={summary} />
      <ExpandableSection id="hotspots" title="Top-15 Behavioral Hotspots" summary={summary.sections.hotspots}>
        <HotspotsCard data={data} timeZone={timeZone} />
      </ExpandableSection>
      <ExpandableSection id="conformance" title="Conformance & Allowlist Trends" summary={summary.sections.conformance}>
        <ConformanceTrendsBody data={data} history={snapshot.history} timeZone={timeZone} />
      </ExpandableSection>
      <ExpandableSection id="depth" title="Function Size vs. Module Depth" summary={summary.sections.depth}>
        <DepthAndHygieneBody data={data} />
      </ExpandableSection>
      <ExpandableSection id="dag" title="Module DAG & Layer Boundaries" summary={summary.sections.dag}>
        <ModuleDagView dag={data.moduleDag} />
      </ExpandableSection>
      <ExpandableSection id="coverage" title="Coverage, Test Speed & Commit Hygiene" summary={summary.sections.coverage}>
        <CoverageSpeedHygieneSection data={data} />
      </ExpandableSection>
      <ExpandableSection id="mutation" title="Mutation Testing" summary={summary.sections.mutation}>
        <MutationTestingCard data={data} timeZone={timeZone} />
      </ExpandableSection>
    </div>
  );
}
