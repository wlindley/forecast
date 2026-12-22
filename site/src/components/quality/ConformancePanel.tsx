import { useState, type ReactElement } from "react";
import type { CodeQualityPayload, CodeReviewPayload, HistoryPoint } from "../../data/types";
import { formatLocalIsoDate } from "../../data/timeFormat";
import { SEVERITY_META, classifyViolationKind } from "../../pages/codeQualitySummary";
import type { ViewId } from "../../state/viewRoutes";
import { FullscreenModal } from "../FullscreenModal";
import { githubBlobUrl } from "../HotspotsAndCoverageCards";
import { CoverageBars, SuiteSpeedBars } from "../MetricBars";
import { MutationTestingCard } from "../MutationTestingCard";
import { ScrubPlotSurface } from "../ScrubPlotSurface";

type TrendMetricKey = "allowlist" | "overLimit" | "violations";

const W = 640;
const H = 148;
const PAD_L = 36;
const PAD_R = 12;
const PAD_T = 16;
const PAD_B = 24;

function numMetric(m: Readonly<Record<string, unknown>>, k: string): number | null {
  return typeof m[k] === "number" && Number.isFinite(m[k]) ? (m[k] as number) : null;
}

function violationSum(m: Readonly<Record<string, unknown>>): number | null {
  const keys = ["cycleCount", "layerViolationCount", "deepImportCount", "thinEntrypointCount", "strayFakeCount", "fakeMissingBoundaryCount"];
  const vals = keys.map((k) => numMetric(m, k));
  return vals.every((v) => v !== null) ? vals.reduce((acc, v) => acc + (v ?? 0), 0) : null;
}

function extractTrendPoints(
  history: readonly HistoryPoint[],
  metric: TrendMetricKey,
  timeZone?: string,
): readonly { readonly label: string; readonly value: number }[] {
  const getter = metric === "allowlist"
    ? (m: Readonly<Record<string, unknown>>) => numMetric(m, "allowlistSize")
    : metric === "overLimit"
      ? (m: Readonly<Record<string, unknown>>) => numMetric(m, "overLimitFunctionCount")
      : violationSum;
  return history
    .map((pt) => ({ label: formatLocalIsoDate(pt.timestamp, timeZone), value: getter(pt.metrics) }))
    .filter((r): r is { readonly label: string; readonly value: number } => r.value !== null);
}

function ConformanceKpiGrid({ cq }: { readonly cq: CodeQualityPayload }): ReactElement {
  const c = cq.conformance;
  const dagViols = cq.moduleDag.edges.filter((e) => e.violationKinds.length > 0).length;
  return (
    <section className="kpi-4-grid" aria-label="Conformance KPIs">
      <div className={`kpi-tile ${c.passed && c.newViolationCount === 0 ? "" : "err"}`}>
        <div className="kpi-label"><span>CI Ratchet</span><span className={`pill ${c.passed ? "pill--ok" : "pill--err"}`}>{c.passed ? "✓ PASS" : "✕ FAIL"}</span></div>
        <div className={`kpi-val ${c.passed ? "kpi-val--ok" : "kpi-val--err"}`}>{c.passed ? "PASS" : "FAIL"}</div>
        <div className="kpi-sub">Allowlist: {c.allowlistSize} ({c.newViolationCount} new · {c.staleAllowlistCount} stale)</div>
      </div>
      <div className={`kpi-tile ${dagViols > 0 ? "err" : ""}`}>
        <div className="kpi-label"><span>DAG Violations</span></div>
        <div className="kpi-val">{dagViols}</div>
        <div className="kpi-sub">{cq.moduleDag.packages.length} packages verified</div>
      </div>
      <div className={`kpi-tile ${c.overLimitFunctionCount > 0 ? "warn" : ""}`}>
        <div className="kpi-label"><span>Functions &gt; {c.maxSlocLimit} SLOC</span></div>
        <div className="kpi-val">{c.overLimitFunctionCount}</div>
        <div className="kpi-sub">of {c.totalFunctions} total functions</div>
      </div>
      <div className={`kpi-tile ${c.testHygiene.mockUsageCount > 0 ? "err" : ""}`}>
        <div className="kpi-label"><span>Mock / Patch Imports</span></div>
        <div className="kpi-val">{c.testHygiene.mockUsageCount}</div>
        <div className="kpi-sub">Hand-written fakes only</div>
      </div>
    </section>
  );
}

function OffendersTable({ cq }: { readonly cq: CodeQualityPayload }): ReactElement | null {
  const c = cq.conformance;
  if (c.topOffenders.length === 0) return null;
  return (
    <div className="qtable-wrap">
      <table className="qtable">
        <thead><tr><th>Offender (&gt;{c.maxSlocLimit} SLOC)</th><th>Symbol</th><th className="r">SLOC</th></tr></thead>
        <tbody>
          {c.topOffenders.map((off) => (
            <tr key={`${off.path}:${off.line}:${off.symbol}`}>
              <td className="mono"><a className="ext-link" href={githubBlobUrl(cq.repository, cq.evaluatedSha, off.path, off.line)} target="_blank" rel="noreferrer">{off.path}:{off.line}</a></td>
              <td className="mono">{off.symbol}</td>
              <td className="r mono">{off.sloc}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PincerStatusCard({ cq }: { readonly cq: CodeQualityPayload }): ReactElement {
  const c = cq.conformance;
  const nonZero = Object.entries(c.violationCounts).filter(([, count]) => count > 0);
  const zeroCount = Object.values(c.violationCounts).filter((count) => count === 0).length;
  return (
    <section className="card card--padded">
      <div className="card-head"><h2>Anti-Goodhart Pincers &amp; Ratchet Status</h2><span className="pill mono">{cq.toolVersions.versionTag}</span></div>
      <div className="pincer-grid">
        <div className="pincer-tile"><div className="kpi-label">Median Module Depth</div><div className="kpi-value mono">{c.moduleDepth.medianDepthRatio.toFixed(2)}</div><div className="meta">{c.moduleDepth.passThroughCount} pass-throughs</div></div>
        <div className="pincer-tile"><div className="kpi-label">Test Hygiene</div><div className="kpi-value mono">{c.testHygiene.testMethodCount} tests</div><div className="meta">{c.testHygiene.strayFakeCount} stray · {c.testHygiene.zeroAssertionTestCount} zero-assert · {c.testHygiene.privateAttrAccessCount} priv</div></div>
      </div>
      <div className="pill-row">
        {nonZero.map(([kind, count]) => {
          const info = classifyViolationKind(kind);
          return <span key={kind} className={`pill mono ${SEVERITY_META[info.severity].pillClass}`}>{info.label}: {count}</span>;
        })}
        <span className="pill pill--muted">{zeroCount} check{zeroCount === 1 ? "" : "s"} at 0 violations</span>
      </div>
      <OffendersTable cq={cq} />
    </section>
  );
}

function TrendStepSvg({ points, activeIndex, title }: { readonly points: readonly { readonly label: string; readonly value: number }[]; readonly activeIndex: number; readonly title: string }): ReactElement {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const maxY = Math.max(1, ...points.map((p) => p.value));
  const coords = points.map((p, i) => ({ x: points.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (i / (points.length - 1)) * plotW, y: PAD_T + plotH - (Math.max(0, p.value) / maxY) * plotH }));
  const d = coords.map((c, i) => (i === 0 ? `M${c.x.toFixed(1)},${c.y.toFixed(1)}` : `H${c.x.toFixed(1)} V${c.y.toFixed(1)}`)).join(" ");
  const active = coords[Math.max(0, Math.min(coords.length - 1, activeIndex))];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} trend chart`}>
      <line x1={PAD_L} y1={PAD_T + plotH} x2={W - PAD_R} y2={PAD_T + plotH} stroke="var(--border)" />
      <text x={PAD_L - 5} y={PAD_T + 4} textAnchor="end" fontSize="9.5" fill="var(--muted)">{maxY}</text>
      <text x={PAD_L - 5} y={PAD_T + plotH + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">0</text>
      <path d={d} fill="none" stroke="var(--accent)" strokeWidth="2" />
      {active && <><line x1={active.x} y1={PAD_T} x2={active.x} y2={PAD_T + plotH} stroke="var(--text)" strokeWidth="1" strokeDasharray="3 2" /><circle cx={active.x} cy={active.y} r="4" fill="var(--accent)" stroke="var(--panel)" strokeWidth="1.5" /></>}
      <text x={PAD_L} y={H - 6} fontSize="9.5" fill="var(--muted)">{points[0]?.label}</text>
      <text x={W - PAD_R} y={H - 6} textAnchor="end" fontSize="9.5" fill="var(--muted)">{points[points.length - 1]?.label}</text>
    </svg>
  );
}

function TrendMetricSelector({ metric, maxSlocLimit, onChange, onExpand }: { readonly metric: TrendMetricKey; readonly maxSlocLimit: number; readonly onChange: (m: TrendMetricKey) => void; readonly onExpand: () => void }): ReactElement {
  return (
    <div className="filter-cluster">
      <div className="seg-group" role="group" aria-label="Trend metric">
        <button type="button" className={`seg-btn ${metric === "allowlist" ? "active" : ""}`} onClick={() => onChange("allowlist")}>Allowlist</button>
        <button type="button" className={`seg-btn ${metric === "overLimit" ? "active" : ""}`} onClick={() => onChange("overLimit")}>&gt;{maxSlocLimit} SLOC</button>
        <button type="button" className={`seg-btn ${metric === "violations" ? "active" : ""}`} onClick={() => onChange("violations")}>Violations</button>
      </div>
      <button type="button" className="expand-btn" onClick={onExpand} aria-label="Expand quality trend chart">⤢</button>
    </div>
  );
}

function ScrubbableQualityTrendCard({
  history,
  maxSlocLimit,
  timeZone,
  onScrubLockChange,
}: {
  readonly history: readonly HistoryPoint[];
  readonly maxSlocLimit: number;
  readonly timeZone?: string;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [metric, setMetric] = useState<TrendMetricKey>("allowlist");
  const [idx, setIdx] = useState(Math.max(0, history.length - 1));
  const [fsOpen, setFsOpen] = useState(false);
  const points = extractTrendPoints(history, metric, timeZone);
  const clamped = Math.max(0, Math.min(Math.max(0, points.length - 1), idx));
  const active = points[clamped];
  const label = metric === "allowlist" ? "Allowlist Size" : metric === "overLimit" ? `>${maxSlocLimit} SLOC Functions` : "Structural Violations";
  const plot = (
    <ScrubPlotSurface pointCount={points.length} padLeft={PAD_L} padRight={PAD_R} viewBoxWidth={W} activeIndex={clamped} onScrubIndex={setIdx} onScrubLockChange={onScrubLockChange} ariaLabel={`${label} scrub`}>
      <TrendStepSvg points={points} activeIndex={clamped} title={label} />
    </ScrubPlotSurface>
  );
  return (
    <section className="chart-card">
      <div className="readout-bar">
        <div className="readout-lines">
          <div className="readout-l1">Quality Trend · {label}</div>
          <div className="readout-l2">{active ? <><span className="ro-act">{active.label}</span><span className="ro-q">{active.value}</span></> : <span className="meta">Awaiting quality history points</span>}</div>
        </div>
        <TrendMetricSelector metric={metric} maxSlocLimit={maxSlocLimit} onChange={setMetric} onExpand={() => setFsOpen(true)} />
      </div>
      {points.length > 0 && plot}
      <FullscreenModal open={fsOpen} title={`Quality Trend — ${label}`} onClose={() => setFsOpen(false)}>{plot}</FullscreenModal>
    </section>
  );
}

function BranchCoverageCard({ cq }: { readonly cq: CodeQualityPayload }): ReactElement {
  const { coverage: cov } = cq;
  const dc = cov.diffCoverage;
  return (
    <section className="card card--padded">
      <div className="card-head"><h2>Branch &amp; Diff Coverage</h2><span className="pill">Report-only</span></div>
      {cov.available ? (
        <>
          <p className="meta">Overall <strong className="mono">{cov.overallBranchCoveragePct?.toFixed(1) ?? "—"}%</strong> ({cov.coveredBranches}/{cov.totalBranches} branches)</p>
          <div className="insp-block-gap"><CoverageBars packages={cov.packages} /></div>
        </>
      ) : <p className="meta">Unavailable — {cov.reason ?? "skipped"}</p>}
      <div className="pincer-tile insp-block-gap">
        <div className="kpi-label">Latest Diff Coverage</div>
        <div className="kpi-value mono">{dc.available && dc.diffBranchCoveragePct !== null ? `${dc.diffBranchCoveragePct.toFixed(1)}% (${dc.commitShortSha})` : "n/a"}</div>
      </div>
    </section>
  );
}

function TestSpeedHygieneCard({ cq }: { readonly cq: CodeQualityPayload }): ReactElement {
  const { testSpeed: spd, commitHygiene: hyg } = cq;
  return (
    <section className="card card--padded">
      <div className="card-head"><h2>Test Speed &amp; Commit Hygiene</h2><span className="pill">Report-only</span></div>
      {spd.available ? (
        <>
          <p className="meta">{spd.totalTests} tests in <strong className="mono">{spd.totalDurationSeconds.toFixed(2)}s</strong> ({spd.allPassed ? "all passed" : "failures"})</p>
          <div className="insp-block-gap"><SuiteSpeedBars suites={spd.suites} /></div>
        </>
      ) : <p className="meta">Test timings unavailable.</p>}
      <div className="pincer-tile insp-block-gap">
        <div className="kpi-label">{hyg.windowDays}d Commit Size (&le;{hyg.limitLoc} LOC)</div>
        <div className="kpi-value mono">{hyg.pctUnderLimit !== null ? `${hyg.pctUnderLimit.toFixed(1)}% (${hyg.underLimitCount}/${hyg.commitCount})` : "n/a"}</div>
      </div>
    </section>
  );
}

export function ConformancePanel({
  cq,
  cr,
  history,
  timeZone,
  onNavigate,
  onScrubLockChange,
}: {
  readonly cq: CodeQualityPayload;
  readonly cr: CodeReviewPayload | null;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  return (
    <div className="stack">
      <ConformanceKpiGrid cq={cq} />
      <PincerStatusCard cq={cq} />
      <ScrubbableQualityTrendCard history={history} maxSlocLimit={cq.conformance.maxSlocLimit} timeZone={timeZone} onScrubLockChange={onScrubLockChange} />
      <div className="two-up-grid"><BranchCoverageCard cq={cq} /><TestSpeedHygieneCard cq={cq} /></div>
      <MutationTestingCard data={cq} timeZone={timeZone} />
      {cr && (
        <details className="tier3">
          <summary><span>Advisory LLM Judge Health</span><span className="nowrap-inline"><span className={`pill ${cr.judgeHealth.quotaCapped ? "pill--warn" : "pill--ok"}`}>{cr.judgeHealth.quotaCapped ? "▲ Paused (≥75% cap)" : "✓ Ready"}</span> <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
          <div className="tier3-body">
            <p className="meta">Nightly on main only (never gates PRs). Pauses automatically when Claude weekly quota reaches &ge;75%.</p>
            <button type="button" className="cross-link-btn" onClick={() => onNavigate("ops", { tab: "spend" })}><span>Inspect Claude Quota Gauge &amp; Spend</span><span className="nowrap-inline">Ops &amp; Spend →</span></button>
          </div>
        </details>
      )}
    </div>
  );
}
