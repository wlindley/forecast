import { useState, type ReactElement } from "react";
import type {
  CodeQualityPayload,
  CodeReviewDimensionId,
  CodeReviewDimensionSummary,
  CodeReviewFinding,
  CodeReviewJudgeHealth,
  CodeReviewPayload,
  SectionStatus,
} from "../../data/types";
import { formatLocalDateTime, formatUtcIso } from "../../data/timeFormat";
import type { ViewId } from "../../state/viewRoutes";
import { InspectorShell } from "../InspectorShell";
import { githubBlobRangeUrl } from "../ModuleDrillDownCard";
import { githubBlobUrl } from "../HotspotsAndCoverageCards";
import {
  DIMENSION_SHORT,
  barsPillClass,
  buildDagGraph,
  buildUnifiedModules,
  isJudgeAttentionNeeded,
  type DagPackageNode,
  type UnifiedModuleRow,
} from "./qualityModels";

const LEVEL_KEYS = ["1", "2", "3", "4", "5"] as const;

function JudgeAttentionBanner({
  cr,
  status,
  summary,
  onNavigate,
}: {
  readonly cr: CodeReviewPayload;
  readonly status: SectionStatus;
  readonly summary: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement | null {
  if (!isJudgeAttentionNeeded(cr, status)) return null;
  const isErr = status === "error" || cr.judgeHealth.quotaUnavailable === true;
  return (
    <div className={`status-banner ${isErr ? "status-banner--err" : ""}`} role="status" data-judge-banner="1">
      <span>{isErr ? "✕" : "▲"} Advisory LLM Judge: {cr.judgeHealth.quotaCapped ? "Paused (Claude quota cap reached)" : summary || status}</span>
      <button type="button" className="contrib-jump" onClick={() => onNavigate("ops", { tab: "spend" })}>Quota &amp; Spend in Ops →</button>
    </div>
  );
}

function BarsDimensionCard({
  dim,
  isActive,
  onToggle,
}: {
  readonly dim: CodeReviewDimensionSummary;
  readonly isActive: boolean;
  readonly onToggle: (dim: CodeReviewDimensionId) => void;
}): ReactElement {
  const total = LEVEL_KEYS.reduce((acc, k) => acc + (dim.distribution[k] ?? 0), 0);
  return (
    <button type="button" className={`bars-card ${isActive ? "active" : ""}`} aria-pressed={isActive} data-bars-dim={dim.id} onClick={() => onToggle(dim.id)}>
      <div className="bars-head">
        <span className="bars-dim">{DIMENSION_SHORT[dim.id]}</span>
        <span className="bars-median">Med: <strong>{dim.medianLabel}</strong></span>
      </div>
      <div className="bars-track">
        {LEVEL_KEYS.map((lvl) => {
          const count = dim.distribution[lvl] ?? 0;
          if (count <= 0) return null;
          return <div key={lvl} className={`bars-seg l${lvl}`} style={{ width: `${(total > 0 ? (count / total) * 100 : 0).toFixed(1)}%` }} title={`L${lvl} ${dim.anchorLabels[lvl]}: ${count}`}>{count}</div>;
        })}
      </div>
      <div className="bars-anchors-row">
        <span>L1 {dim.anchorLabels["1"]}</span><span>L3 {dim.anchorLabels["3"]}</span><span>L5 {dim.anchorLabels["5"]}</span>
      </div>
    </button>
  );
}

function BarsDistributionStrip({
  dimensions,
  activeDim,
  onToggleDim,
}: {
  readonly dimensions: readonly CodeReviewDimensionSummary[];
  readonly activeDim: CodeReviewDimensionId | null;
  readonly onToggleDim: (dim: CodeReviewDimensionId) => void;
}): ReactElement {
  return (
    <section className="bars-grid" aria-label="Ordinal BARS dimensions">
      {dimensions.map((dim) => <BarsDimensionCard key={dim.id} dim={dim} isActive={activeDim === dim.id} onToggle={onToggleDim} />)}
    </section>
  );
}

function ModuleInspectorHeader({ row, timeZone }: { readonly row: UnifiedModuleRow; readonly timeZone?: string }): ReactElement {
  const m = row.module;
  return (
    <div className="insp-section">
      <div className="insp-row-head"><strong className="mono">{m.path}</strong>{row.weaklyTested && <span className="pill pill--err">Hot &amp; Weak</span>}</div>
      <div className="insp-meta-line">Evaluated UTC: {formatUtcIso(m.evaluatedAt)} ({formatLocalDateTime(m.evaluatedAt, timeZone)})</div>
      <div className="insp-meta-line">{m.modelId} · rubric v{m.rubricVersion} · {m.sloc} SLOC</div>
    </div>
  );
}

function FindingQuoteCard({
  finding,
  repository,
  evaluatedSha,
}: {
  readonly finding: CodeReviewFinding;
  readonly repository: string;
  readonly evaluatedSha: string;
}): ReactElement {
  return (
    <div className="finding-item">
      <div className="finding-head">
        <span className={`pill ${finding.polarity === "strength" ? "pill--ok" : "pill--warn"}`}>{finding.polarity}</span>
        <a className="ext-link mono" href={githubBlobRangeUrl(repository, evaluatedSha, finding.path, finding.startLine, finding.endLine)} target="_blank" rel="noreferrer">
          L{finding.startLine}{finding.endLine !== finding.startLine ? `-L${finding.endLine}` : ""}
        </a>
      </div>
      <p className="finding-claim">{finding.claim}</p>
      <pre className="code-quote">{finding.quote}</pre>
    </div>
  );
}

function ModuleInspectorBars({
  row,
  repository,
  dimensions,
}: {
  readonly row: UnifiedModuleRow;
  readonly repository: string;
  readonly dimensions: readonly CodeReviewDimensionSummary[];
}): ReactElement {
  const m = row.module;
  return (
    <div className="insp-section">
      <div className="card-title insp-section-title">BARS Anchors &amp; Grounded Quotes</div>
      <div className="bars-dim-list">
        {dimensions.map((dim) => {
          const sc = m.scores[dim.id];
          return (
            <div key={dim.id} className="bars-dim-item">
              <div className="insp-row-head">
                <span className="kpi-label">{DIMENSION_SHORT[dim.id]}</span>
                <span className={barsPillClass(sc.level)}>{sc.level !== null ? `L${sc.level} · ${sc.anchorLabel}` : sc.anchorLabel}</span>
              </div>
              {sc.findings.length > 0 && (
                <div className="finding-list">
                  {sc.findings.map((f, idx) => <FindingQuoteCard key={`${f.path}:${f.startLine}-${idx}`} finding={f} repository={repository} evaluatedSha={m.evaluatedSha} />)}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ModuleInspectorProxies({ row, repository }: { readonly row: UnifiedModuleRow; readonly repository: string }): ReactElement {
  const p = row.module.proxies;
  const survivors = row.mutation?.survivors ?? [];
  return (
    <div className="insp-section">
      <div className="card-title insp-section-title">Deterministic Proxies &amp; Mutation</div>
      <div className="insp-kv-grid">
        <div className="insp-kv"><div className="insp-k">Depth Ratio</div><div className="insp-v">{p.d1.depthRatio.toFixed(2)}</div></div>
        <div className="insp-kv"><div className="insp-k">Hotspot Rank</div><div className="insp-v">{p.d2.hotspotRank.toFixed(2)}</div></div>
        <div className="insp-kv"><div className="insp-k">Branch Cov</div><div className="insp-v">{row.branchCoveragePct !== null ? `${row.branchCoveragePct.toFixed(1)}%` : "n/a"}</div></div>
        <div className="insp-kv"><div className="insp-k">Mutation</div><div className="insp-v">{row.mutationScorePct !== null ? `${row.mutationScorePct.toFixed(1)}% (${row.survivedCount ?? 0} surv)` : "n/a"}</div></div>
      </div>
      {survivors.length > 0 && row.mutation && (
        <ul className="survivor-list">
          {survivors.slice(0, 5).map((s, idx) => (
            <li key={`${s.line}-${idx}`}>
              <a className="ext-link mono" href={githubBlobUrl(repository, row.mutation!.evaluatedSha, row.mutation!.path, s.line)} target="_blank" rel="noreferrer">L{s.line}</a>{" "}
              <span className="mono">{s.operator}</span>: {s.summary}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ModuleInspectorDagHops({ pkgName, node, onJumpDag }: { readonly pkgName: string; readonly node: DagPackageNode | undefined; readonly onJumpDag: (pkg: string) => void }): ReactElement {
  return (
    <div className="insp-section">
      <div className="card-title">1-Hop DAG Neighborhood ({pkgName})</div>
      <div className="insp-meta-line">Depends on ({node?.dependsOn.length ?? 0}):</div>
      <div className="hop-chips">
        {node && node.dependsOn.length > 0 ? node.dependsOn.map((d) => <button key={d} type="button" className="hop-chip" onClick={() => onJumpDag(d)}>↑ {d}</button>) : <span className="meta">None (foundation)</span>}
      </div>
      <div className="insp-meta-line">Used by ({node?.usedBy.length ?? 0}):</div>
      <div className="hop-chips">
        {node && node.usedBy.length > 0 ? node.usedBy.map((u) => <button key={u} type="button" className="hop-chip" onClick={() => onJumpDag(u)}>↓ {u}</button>) : <span className="meta">None (top band)</span>}
      </div>
    </div>
  );
}

function JudgeHealthDrawer({ health, onNavigate }: { readonly health: CodeReviewJudgeHealth; readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void }): ReactElement {
  return (
    <details className="tier3">
      <summary><span>Judge Health Telemetry ({health.activeModelId})</span><span className="tier3-meta mono">rubric v{health.rubricVersion} · <span className="tier3-chev" aria-hidden="true">▾</span></span></summary>
      <div className="tier3-body">
        <div className="insp-kv-grid">
          <div className="insp-kv"><div className="insp-k">Citation Grounding</div><div className="insp-v">{health.citationGroundingPct !== null ? `${health.citationGroundingPct.toFixed(1)}%` : "—"}</div></div>
          <div className="insp-kv"><div className="insp-k">30d Flip Rate</div><div className="insp-v">{health.flipRate30dPct !== null ? `${health.flipRate30dPct.toFixed(1)}%` : "Pending"}</div></div>
          <div className="insp-kv"><div className="insp-k">Cache Hit Rate</div><div className="insp-v">{health.cacheHitRatePct !== null ? `${health.cacheHitRatePct.toFixed(1)}%` : "—"}</div></div>
          <div className="insp-kv"><div className="insp-k">Rubric Hash</div><div className="insp-v">{health.rubricHash}</div></div>
        </div>
        <button type="button" className="cross-link-btn" onClick={() => onNavigate("ops", { tab: "spend" })}><span>Inspect Claude Quota &amp; Spend Cap</span><span className="nowrap-inline">Quota &amp; Spend in Ops →</span></button>
      </div>
    </details>
  );
}

function ModuleLedgerRow({ row, selected, onSelect }: { readonly row: UnifiedModuleRow; readonly selected: boolean; readonly onSelect: (path: string) => void }): ReactElement {
  return (
    <tr className={selected ? "is-clickable selected" : "is-clickable"} data-module-row={row.module.path} onClick={() => onSelect(row.module.path)}>
      <td className="col-pin">
        <div className="model-cell">
          <button type="button" className="link-btn model-name" onClick={(e) => { e.stopPropagation(); onSelect(row.module.path); }} title={row.module.path}>{row.module.path}</button>
          <div className="model-sub">
            <span>{row.module.package}{row.layerBand !== null ? ` · B${row.layerBand}` : ""}</span>
            {row.weaklyTested && <span className="pill pill--err">Hot &amp; Weak</span>}
          </div>
        </div>
      </td>
      <td><span className={barsPillClass(row.worstLevel <= 5 ? row.worstLevel : null)}>{row.worstLevel <= 5 ? `L${row.worstLevel} ${row.worstLabel}` : row.worstLabel}</span></td>
      <td className="r mono">{row.branchCoveragePct !== null ? `${row.branchCoveragePct.toFixed(1)}%` : "—"}</td>
      <td className="r col-desktop-only mono">{row.mutationScorePct !== null ? `${row.mutationScorePct.toFixed(1)}%` : "—"}</td>
    </tr>
  );
}

function ModuleLedgerCard({
  rows,
  evaluatedCount,
  eligibleCount,
  activeDim,
  selectedPath,
  onSelect,
  onNavigate,
}: {
  readonly rows: readonly UnifiedModuleRow[];
  readonly evaluatedCount: number;
  readonly eligibleCount: number;
  readonly activeDim: CodeReviewDimensionId | null;
  readonly selectedPath: string;
  readonly onSelect: (path: string) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  return (
    <section className="card">
      <div className="card-header">
        <span className="card-title">Worst-First Module Ledger ({evaluatedCount}/{eligibleCount})</span>
        <button type="button" className="cta-inline" onClick={() => onNavigate("ops", { tab: "spend" })}>Quota &amp; Spend in Ops →</button>
      </div>
      {rows.length === 0 ? <div className="insp-section"><p className="meta">No evaluated modules yet.</p></div> : (
        <div className="qtable-wrap">
          <table className="qtable">
            <thead><tr><th className="col-pin">Module</th><th>{activeDim ? DIMENSION_SHORT[activeDim] : "Worst BARS"}</th><th className="r">Branch Cov</th><th className="r col-desktop-only">Mutation</th></tr></thead>
            <tbody>{rows.map((row) => <ModuleLedgerRow key={row.module.path} row={row} selected={row.module.path === selectedPath} onSelect={onSelect} />)}</tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function BarsLedgerPanel({
  cr,
  cq,
  status,
  summary,
  activeDim,
  selectedModule,
  timeZone,
  onToggleDim,
  onSelectModule,
  onJumpDag,
  onNavigate,
}: {
  readonly cr: CodeReviewPayload;
  readonly cq: CodeQualityPayload | null;
  readonly status: SectionStatus;
  readonly summary: string;
  readonly activeDim: CodeReviewDimensionId | null;
  readonly selectedModule: string;
  readonly timeZone?: string;
  readonly onToggleDim: (dim: CodeReviewDimensionId) => void;
  readonly onSelectModule: (path: string) => void;
  readonly onJumpDag: (pkg: string) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  const [mobileOpen, setMobileOpen] = useState(false);
  const rows = buildUnifiedModules(cr, cq, activeDim);
  const activeRow = rows.find((r) => r.module.path === selectedModule) ?? rows[0] ?? null;
  const dagGraph = cq ? buildDagGraph(cq.moduleDag, cr) : null;
  const handleSelect = (path: string): void => { onSelectModule(path); setMobileOpen(true); };
  return (
    <div className="stack">
      <JudgeAttentionBanner cr={cr} status={status} summary={summary} onNavigate={onNavigate} />
      <BarsDistributionStrip dimensions={cr.dimensions} activeDim={activeDim} onToggleDim={onToggleDim} />
      <div className="bench-grid">
        <div className="bench-main">
          <ModuleLedgerCard rows={rows} evaluatedCount={cr.coverage.evaluatedModuleCount} eligibleCount={cr.coverage.eligibleModuleCount} activeDim={activeDim} selectedPath={activeRow?.module.path ?? ""} onSelect={handleSelect} onNavigate={onNavigate} />
          <JudgeHealthDrawer health={cr.judgeHealth} onNavigate={onNavigate} />
        </div>
        <InspectorShell title="Unified Module Inspector" badge={activeRow?.layerBand !== null && activeRow ? <span className="pill pill--muted">Band {activeRow.layerBand}</span> : null} mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)}>
          {activeRow ? (
            <>
              <ModuleInspectorHeader row={activeRow} timeZone={timeZone} />
              <ModuleInspectorBars row={activeRow} repository={cr.repository} dimensions={cr.dimensions} />
              <ModuleInspectorProxies row={activeRow} repository={cr.repository} />
              <ModuleInspectorDagHops pkgName={activeRow.module.package} node={dagGraph?.nodeMap.get(activeRow.module.package)} onJumpDag={(p) => { setMobileOpen(false); onJumpDag(p); }} />
            </>
          ) : <div className="insp-section"><p className="meta">Select any module to inspect BARS anchors, quotes, and DAG hops.</p></div>}
        </InspectorShell>
      </div>
    </div>
  );
}
