import type { ReactElement } from "react";
import type {
  CodeReviewDimensionId, CodeReviewDimensionSummary, CodeReviewJudgeHealth,
  CodeReviewModule, CodeReviewPayload, HistoryPoint,
} from "../data/types";
import { QualityTrendChart } from "./QualityTrendChart";

const LEVEL_KEYS = ["1", "2", "3", "4", "5"] as const;
const DIM_MEDIAN_KEYS: Readonly<Record<CodeReviewDimensionId, string>> = {
  d1_module_depth: "d1Median", d2_cohesion_stamina: "d2Median",
  d3_test_discipline: "d3Median", d4_interface_ergonomics: "d4Median",
};

export function anchorPillClass(level: number | null): string {
  if (level === null) return "pill";
  if (level >= 4) return "pill pill--ok";
  if (level === 3) return "pill pill--accent";
  if (level === 2) return "pill pill--warn";
  return "pill pill--err";
}

function fmtDelta(delta: number | null | undefined): string {
  if (delta === null || delta === undefined) return "";
  return delta > 0 ? `+${delta}` : String(delta);
}

function numMetric(m: Readonly<Record<string, unknown>>, k: string): number | null {
  return typeof m[k] === "number" && Number.isFinite(m[k]) ? (m[k] as number) : null;
}

const COMPACT_DIM_HEADERS: Readonly<Record<CodeReviewDimensionId, string>> = {
  d1_module_depth: "D1 Depth",
  d2_cohesion_stamina: "D2 Cohesion",
  d3_test_discipline: "D3 Tests",
  d4_interface_ergonomics: "D4 Ergonomics",
};

function DimensionStripCard({
  dim, history, timeZone,
}: {
  readonly dim: CodeReviewDimensionSummary;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  const total = LEVEL_KEYS.reduce((acc, k) => acc + (dim.distribution[k] ?? 0), 0);
  const medKey = DIM_MEDIAN_KEYS[dim.id];
  return (
    <div className="pincer-tile" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
      <div>
        <div className="card-head" style={{ marginBottom: "0.45rem" }}>
          <div>
            <div className="kpi-label">{dim.shortLabel}</div>
            <div className="meta">{dim.title} · {dim.authority}</div>
          </div>
          <span className={anchorPillClass(dim.medianLevel)}>
            Median: {dim.medianLabel}{dim.medianDelta30d !== null ? ` (${fmtDelta(dim.medianDelta30d)} 30d)` : ""}
          </span>
        </div>
        <div className="dist-strip" aria-label={`${dim.shortLabel} level distribution`}>
          {LEVEL_KEYS.map((lvl) => {
            const count = dim.distribution[lvl] ?? 0;
            const pct = total > 0 ? Math.round((count / total) * 100) : 0;
            const d30 = dim.distributionDelta30d ? dim.distributionDelta30d[lvl] : null;
            return (
              <div key={lvl} className="dist-row">
                <span className="mono">{lvl} · {dim.anchorLabels[lvl]}</span>
                <div className="bar-track">
                  <div className={`bar-fill ${Number(lvl) >= 4 ? "bar-fill--ok" : Number(lvl) === 3 ? "bar-fill--accent" : Number(lvl) === 2 ? "bar-fill--warn" : "bar-fill--err"}`} style={{ width: `${pct}%` }} />
                </div>
                <span className="mono dist-count">{count}{d30 !== null ? ` (${fmtDelta(d30)})` : ""}</span>
              </div>
            );
          })}
        </div>
      </div>
      <div style={{ marginTop: "0.65rem" }}>
        <QualityTrendChart
          title={`${dim.shortLabel} Median`} history={history} valueOf={(m) => numMetric(m, medKey)}
          versionKey="versionTag" yMin={1} yMax={5}
          formatLatest={(v) => `${v} · ${dim.anchorLabels[String(v)] ?? String(v)}`}
          timeZone={timeZone}
        />
      </div>
    </div>
  );
}

export function DimensionDistributionsCard({
  data, history, timeZone,
}: {
  readonly data: CodeReviewPayload;
  readonly history: readonly HistoryPoint[];
  readonly timeZone?: string;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-head">
        <h2>Dimension Distributions &amp; Ordinal Median Trends</h2>
        <div className="topbar-meta">
          <span className="pill">Advisory · No Composite Score</span>
          <span className="pill mono">{data.coverage.evaluatedModuleCount}/{data.coverage.eligibleModuleCount} modules</span>
        </div>
      </div>
      <div className="grid-2x2">
        {data.dimensions.map((dim) => <DimensionStripCard key={dim.id} dim={dim} history={history} timeZone={timeZone} />)}
      </div>
    </section>
  );
}

export function ModuleHeatmapCard({
  data, selectedPath, onSelect,
}: { readonly data: CodeReviewPayload; readonly selectedPath: string | null; readonly onSelect: (path: string) => void }): ReactElement {
  const ordered: readonly CodeReviewModule[] = data.modules;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Module &times; Dimension Heatmap (Hotspot Priority)</h2>
        <span className="meta">Click any module to inspect paired deterministic proxies &amp; grounded citations.</span>
      </div>
      {ordered.length === 0 ? (
        <p className="meta">No eligible modules have been evaluated yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Module</th><th className="num">Hotspot</th><th className="num">SLOC</th>
                {data.dimensions.map((d) => <th key={d.id} title={d.shortLabel}>{COMPACT_DIM_HEADERS[d.id] ?? d.shortLabel}</th>)}
                <th>Model</th>
              </tr>
            </thead>
            <tbody>
              {ordered.map((mod) => (
                <tr
                  key={mod.path}
                  className={mod.path === selectedPath ? "row--selected row--clickable" : "row--clickable"}
                  onClick={() => onSelect(mod.path)}
                >
                  <td className="mono">
                    <button type="button" className="link-btn mono" onClick={(e) => { e.stopPropagation(); onSelect(mod.path); }}>{mod.path}</button>
                  </td>
                  <td className="mono num">{mod.hotspotRank.toFixed(2)}</td>
                  <td className="mono num">{mod.sloc}</td>
                  {data.dimensions.map((d) => {
                    const sc = mod.scores[d.id];
                    return (
                      <td key={d.id}>
                        <span className={anchorPillClass(sc.level)} title={sc.level !== null ? `Level ${sc.level}/5` : "No matched test file"}>
                          {sc.anchorLabel}
                        </span>
                      </td>
                    );
                  })}
                  <td className="mono">{mod.modelId}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function JudgeHealthFooterCard({ health }: { readonly health: CodeReviewJudgeHealth }): ReactElement {
  const flipOk = health.flipRate30dPct !== null && health.flipRate30dPct <= 10.0;
  const flipClass = health.flipRate30dPct === null ? "pill" : flipOk ? "pill pill--ok" : "pill pill--warn";
  const quotaText = health.claudeWeeklyUsedPct !== null || health.claudeFiveHourUsedPct !== null
    ? `W:${health.claudeWeeklyUsedPct ?? "—"}% / 5h:${health.claudeFiveHourUsedPct ?? "—"}%`
    : "Unavailable";
  return (
    <section className="card" aria-label="Judge health telemetry">
      <div className="card-head">
        <h2>Judge Health &amp; Anti-Drift Telemetry</h2>
        <div className="topbar-meta">
          <span className="pill mono">{health.activeModelId}</span>
          <span className="pill mono">rubric v{health.rubricVersion} ({health.rubricHash})</span>
          {health.quotaUnavailable && <span className="pill pill--err">Quota telemetry unavailable</span>}
          {health.quotaCapped && !health.quotaUnavailable && (
            <span className="pill pill--warn">Claude quota capped (&ge;{health.maxClaudeQuotaPct}%)</span>
          )}
        </div>
      </div>
      <div className="pincer-grid">
        <div className="pincer-tile">
          <div className="kpi-label">Citation Grounding</div>
          <div className="kpi-value mono">{health.citationGroundingPct !== null ? `${health.citationGroundingPct.toFixed(1)}%` : "—"}</div>
          <div className="meta">{health.groundedCitations}/{health.totalCitations} quotes verified</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">30-Day Flip Rate</div>
          <div className="kpi-value"><span className={flipClass}>{health.flipRate30dPct !== null ? `${health.flipRate30dPct.toFixed(1)}%` : "Pending"}</span></div>
          <div className="meta">{health.auditComparisons30d} audits · target &le;10%</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Cache Hit Rate</div>
          <div className="kpi-value mono">{health.cacheHitRatePct !== null ? `${health.cacheHitRatePct.toFixed(1)}%` : "—"}</div>
          <div className="meta">{health.cacheHits} hits · {health.cacheMisses} misses</div>
        </div>
        <div className="pincer-tile">
          <div className="kpi-label">Claude Quota &amp; Spend</div>
          <div className="kpi-value mono">{quotaText}</div>
          <div className="meta">cap &lt;{health.maxClaudeQuotaPct}% · ${health.monthlySpendUsd.toFixed(2)} est. MTD</div>
        </div>
      </div>
    </section>
  );
}
