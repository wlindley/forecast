import { useState, type ReactElement } from "react";
import type { CodeQualityPayload, CodeReviewPayload } from "../../data/types";
import { FullscreenModal } from "../FullscreenModal";
import { InspectorShell } from "../InspectorShell";
import {
  buildDagGraph,
  computeTransitiveNeighborhood,
  type DagGraphModel,
  type DagPackageNode,
} from "./qualityModels";

interface BoxPos {
  readonly node: DagPackageNode;
  readonly cx: number;
  readonly cy: number;
  readonly bw: number;
  readonly bh: number;
}

const BAND_H = 84;
const BOX_H = 38;
const PAD_X = 24;
const PAD_Y = 34;

function layoutGraph(graph: DagGraphModel, width: number): { readonly positions: readonly BoxPos[]; readonly height: number } {
  const usable = width - 40 - PAD_X;
  const positions: BoxPos[] = [];
  graph.bands.forEach((band, rowIdx) => {
    const items = graph.nodes.filter((n) => n.pkg.layerBand === band);
    const step = usable / Math.max(1, items.length);
    const bw = Math.min(148, Math.max(88, step - 14));
    items.forEach((node, colIdx) => {
      positions.push({ node, cx: 36 + step * (colIdx + 0.5), cy: PAD_Y + rowIdx * BAND_H, bw, bh: BOX_H });
    });
  });
  return { positions, height: Math.max(140, PAD_Y * 2 + Math.max(1, graph.bands.length - 1) * BAND_H + 24) };
}

function bezierEdge(src: BoxPos, dst: BoxPos): string {
  const y1 = src.cy <= dst.cy ? src.cy + src.bh / 2 : src.cy - src.bh / 2;
  const y2 = src.cy <= dst.cy ? dst.cy - dst.bh / 2 : dst.cy + dst.bh / 2;
  const my = (y1 + y2) / 2;
  return `M${src.cx.toFixed(1)},${y1.toFixed(1)} C${src.cx.toFixed(1)},${my.toFixed(1)} ${dst.cx.toFixed(1)},${my.toFixed(1)} ${dst.cx.toFixed(1)},${y2.toFixed(1)}`;
}

function DagEdgesLayer({
  graph,
  posMap,
  focusPkg,
  upstream,
  downstream,
}: {
  readonly graph: DagGraphModel;
  readonly posMap: ReadonlyMap<string, BoxPos>;
  readonly focusPkg: string;
  readonly upstream: ReadonlySet<string>;
  readonly downstream: ReadonlySet<string>;
}): ReactElement {
  return (
    <>
      {graph.edges.map((e) => {
        const src = posMap.get(e.from);
        const dst = posMap.get(e.to);
        if (!src || !dst) return null;
        const active = (e.from === focusPkg && upstream.has(e.to)) || (upstream.has(e.from) && upstream.has(e.to)) || (downstream.has(e.from) && (e.to === focusPkg || downstream.has(e.to)));
        const stroke = e.violating ? "var(--err)" : active ? "var(--accent)" : "var(--muted)";
        return <path key={e.key} d={bezierEdge(src, dst)} fill="none" stroke={stroke} strokeWidth={e.violating || active ? "2.1" : "1.1"} strokeDasharray={e.violating ? "5 3" : undefined} opacity={e.violating || active ? "0.95" : "0.16"} data-violating-edge={e.violating ? "true" : "false"} />;
      })}
    </>
  );
}

function DagNodesLayer({
  positions,
  focusPkg,
  upstream,
  downstream,
  onHover,
  onSelect,
}: {
  readonly positions: readonly BoxPos[];
  readonly focusPkg: string;
  readonly upstream: ReadonlySet<string>;
  readonly downstream: ReadonlySet<string>;
  readonly onHover: (pkg: string | null) => void;
  readonly onSelect: (pkg: string) => void;
}): ReactElement {
  return (
    <>
      {positions.map((p) => {
        const name = p.node.pkg.name;
        const isSel = name === focusPkg;
        const related = isSel || upstream.has(name) || downstream.has(name);
        return (
          <g key={name} opacity={related ? "1" : "0.2"} style={{ cursor: "pointer" }} data-dag-node={name} onMouseEnter={() => onHover(name)} onClick={() => onSelect(name)}>
            <rect x={p.cx - p.bw / 2} y={p.cy - p.bh / 2} width={p.bw} height={p.bh} rx="5" fill={isSel ? "var(--accent-bg)" : "var(--panel)"} stroke={p.node.violationCount > 0 ? "var(--err)" : isSel ? "var(--accent)" : "var(--border)"} strokeWidth={isSel ? "2" : "1.2"} />
            <text x={p.cx} y={p.cy - 1} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--text)">{name}</text>
            <text x={p.cx} y={p.cy + 12} textAnchor="middle" fontSize="9" fill="var(--muted)">{p.node.pkg.moduleCount} mods{p.node.worstBarsLabel ? ` · ${p.node.worstBarsLabel.split(" ")[0]}` : ""}</text>
          </g>
        );
      })}
    </>
  );
}

function TopoDagSvg({
  graph,
  focusPkg,
  width,
  onHover,
  onSelect,
}: {
  readonly graph: DagGraphModel;
  readonly focusPkg: string;
  readonly width: number;
  readonly onHover: (pkg: string | null) => void;
  readonly onSelect: (pkg: string) => void;
}): ReactElement {
  const { positions, height } = layoutGraph(graph, width);
  const posMap = new Map(positions.map((p) => [p.node.pkg.name, p]));
  const { upstream, downstream } = computeTransitiveNeighborhood(graph, focusPkg);
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="forecast-svg" role="img" aria-label="Layered topological package Module DAG" onMouseLeave={() => onHover(null)}>
      {graph.bands.map((band, idx) => (
        <g key={`b-${band}`}>
          <text x="6" y={PAD_Y + idx * BAND_H + 4} fontSize="10" fontWeight="700" fill="var(--muted)">B{band}</text>
          <line x1="28" y1={PAD_Y + idx * BAND_H} x2={width - 8} y2={PAD_Y + idx * BAND_H} stroke="var(--grid-line)" strokeDasharray="2 3" />
        </g>
      ))}
      <DagEdgesLayer graph={graph} posMap={posMap} focusPkg={focusPkg} upstream={upstream} downstream={downstream} />
      <DagNodesLayer positions={positions} focusPkg={focusPkg} upstream={upstream} downstream={downstream} onHover={onHover} onSelect={onSelect} />
    </svg>
  );
}

function DagBandGroup({
  band,
  pkgs,
  open,
  selectedPkg,
  onToggle,
  onSelect,
}: {
  readonly band: number;
  readonly pkgs: readonly DagPackageNode[];
  readonly open: boolean;
  readonly selectedPkg: string;
  readonly onToggle: (band: number) => void;
  readonly onSelect: (pkg: string) => void;
}): ReactElement {
  return (
    <div className="dag-layer-group">
      <button type="button" className="dag-layer-head" onClick={() => onToggle(band)}>
        <span>Band {band} ({pkgs.length} pkg{pkgs.length === 1 ? "" : "s"})</span>
        <span className="mono">{open ? "▾" : "▸"}</span>
      </button>
      {open && pkgs.map((n) => (
        <button key={n.pkg.name} type="button" className={`dag-pkg-row ${selectedPkg === n.pkg.name ? "selected" : ""}`} data-dag-row={n.pkg.name} onClick={() => onSelect(n.pkg.name)}>
          <div><strong className="mono">{n.pkg.name}</strong><div className="meta">{n.pkg.moduleCount} mods{n.worstBarsLabel ? ` · ${n.worstBarsLabel}` : ""}</div></div>
          <div className="op-row-right">
            <span className="mono">↓{n.usedBy.length} · ↑{n.dependsOn.length}</span>
            {n.violationCount > 0 && <span className="pill pill--err">{n.violationCount} viol</span>}
          </div>
        </button>
      ))}
    </div>
  );
}

function PhoneLayerList({ graph, selectedPkg, onSelect }: { readonly graph: DagGraphModel; readonly selectedPkg: string; readonly onSelect: (pkg: string) => void }): ReactElement {
  const [expanded, setExpanded] = useState<Readonly<Record<number, boolean>>>(() => Object.fromEntries(graph.bands.map((b) => [b, true])));
  const toggleBand = (b: number): void => setExpanded((prev) => ({ ...prev, [b]: !prev[b] }));
  return (
    <section className="card">
      {graph.bands.map((band) => (
        <DagBandGroup key={band} band={band} pkgs={graph.nodes.filter((n) => n.pkg.layerBand === band)} open={expanded[band] ?? true} selectedPkg={selectedPkg} onToggle={toggleBand} onSelect={onSelect} />
      ))}
    </section>
  );
}

function PackageSummarySection({ node }: { readonly node: DagPackageNode }): ReactElement {
  return (
    <div className="insp-section">
      <div className="insp-row-head">
        <strong className="mono">{node.pkg.name}</strong>
        <span className={`pill ${node.violationCount > 0 ? "pill--err" : "pill--ok"}`}>{node.violationCount > 0 ? `✕ ${node.violationCount} viol` : "✓ 0 violations"}</span>
      </div>
      <div className="insp-kv-grid insp-block-gap">
        <div className="insp-kv"><div className="insp-k">Modules</div><div className="insp-v">{node.pkg.moduleCount}</div></div>
        <div className="insp-kv"><div className="insp-k">Worst BARS</div><div className="insp-v">{node.worstBarsLabel ?? "—"}</div></div>
        <div className="insp-kv"><div className="insp-k">Fan-In (↓)</div><div className="insp-v">{node.usedBy.length} pkgs</div></div>
        <div className="insp-kv"><div className="insp-k">Fan-Out (↑)</div><div className="insp-v">{node.dependsOn.length} pkgs</div></div>
      </div>
    </div>
  );
}

function PackageHopsSection({
  node,
  cr,
  onSelectPkg,
  onInspectModule,
}: {
  readonly node: DagPackageNode;
  readonly cr: CodeReviewPayload | null;
  readonly onSelectPkg: (pkg: string) => void;
  readonly onInspectModule: (path: string) => void;
}): ReactElement {
  const pkgMods = (cr?.modules ?? []).filter((m) => m.package === node.pkg.name).slice(0, 4);
  return (
    <div className="insp-section">
      <div className="card-title">Depends On ({node.dependsOn.length})</div>
      <div className="hop-chips">
        {node.dependsOn.length > 0 ? node.dependsOn.map((d) => <button key={d} type="button" className="hop-chip" onClick={() => onSelectPkg(d)}>↑ {d}</button>) : <span className="meta">None (Band 0 foundation)</span>}
      </div>
      <div className="card-title insp-block-gap">Used By ({node.usedBy.length})</div>
      <div className="hop-chips">
        {node.usedBy.length > 0 ? node.usedBy.map((u) => <button key={u} type="button" className="hop-chip" onClick={() => onSelectPkg(u)}>↓ {u}</button>) : <span className="meta">None (top band)</span>}
      </div>
      {pkgMods.map((mod) => (
        <button key={mod.path} type="button" className="cross-link-btn" onClick={() => onInspectModule(mod.path)}><span className="mono">{mod.path}</span><span>BARS →</span></button>
      ))}
    </div>
  );
}

function DesktopDagCard({
  graph,
  focusPkg,
  onHover,
  onSelect,
  onExpand,
}: {
  readonly graph: DagGraphModel;
  readonly focusPkg: string;
  readonly onHover: (pkg: string | null) => void;
  readonly onSelect: (pkg: string) => void;
  readonly onExpand: () => void;
}): ReactElement {
  return (
    <section className="card desktop-only">
      <div className="card-header">
        <span className="card-title">Layered Topological DAG (Band 3 → Band 0 · {graph.nodes.length} pkgs)</span>
        <button type="button" className="expand-btn" onClick={onExpand}>⤢ Fullscreen</button>
      </div>
      <div className="dag-svg-wrap"><TopoDagSvg graph={graph} focusPkg={focusPkg} width={680} onHover={onHover} onSelect={onSelect} /></div>
      <div className="dag-svg-note">Hover or click any package to highlight transitive upstream &amp; downstream edges ({graph.totalViolatingEdges} violating).</div>
    </section>
  );
}

function PhoneDagHeader({ count, onExpand }: { readonly count: number; readonly onExpand: () => void }): ReactElement {
  return (
    <div className="subtab-row phone-only-flex">
      <span className="card-meta">Strict 1-way DAG · {count} packages</span>
      <button type="button" className="expand-btn" onClick={onExpand}>⤢ Full Graph (Fullscreen)</button>
    </div>
  );
}

export function ModuleDagPanel({
  cq,
  cr,
  selectedPkg,
  onSelectPkg,
  onInspectModule,
}: {
  readonly cq: CodeQualityPayload;
  readonly cr: CodeReviewPayload | null;
  readonly selectedPkg: string;
  readonly onSelectPkg: (pkg: string) => void;
  readonly onInspectModule: (path: string) => void;
}): ReactElement {
  const [hoverPkg, setHoverPkg] = useState<string | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [fsOpen, setFsOpen] = useState(false);
  const graph = buildDagGraph(cq.moduleDag, cr);
  const activePkg = graph.nodeMap.has(selectedPkg) ? selectedPkg : (graph.nodes[0]?.pkg.name ?? "");
  const focusPkg = hoverPkg ?? activePkg;
  const activeNode = graph.nodeMap.get(focusPkg) ?? graph.nodes[0] ?? null;
  const handleSelect = (pkg: string): void => { onSelectPkg(pkg); setMobileOpen(true); };
  return (
    <div className="stack">
      <PhoneDagHeader count={graph.nodes.length} onExpand={() => setFsOpen(true)} />
      <div className="bench-grid">
        <div className="bench-main">
          <div className="phone-only"><PhoneLayerList graph={graph} selectedPkg={activePkg} onSelect={handleSelect} /></div>
          <DesktopDagCard graph={graph} focusPkg={focusPkg} onHover={setHoverPkg} onSelect={handleSelect} onExpand={() => setFsOpen(true)} />
        </div>
        {activeNode && <InspectorShell title="Package 1-Hop Inspector" badge={<span className="pill pill--accent">Band {activeNode.pkg.layerBand}</span>} mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)}><PackageSummarySection node={activeNode} /><PackageHopsSection node={activeNode} cr={cr} onSelectPkg={handleSelect} onInspectModule={(p) => { setMobileOpen(false); onInspectModule(p); }} /></InspectorShell>}
      </div>
      <FullscreenModal open={fsOpen} title="Strict One-Way Module DAG" subtitle={`Bands 3 → 0 · ${graph.nodes.length} packages · ${graph.totalViolatingEdges} violations`} onClose={() => setFsOpen(false)}><TopoDagSvg graph={graph} focusPkg={focusPkg} width={860} onHover={setHoverPkg} onSelect={onSelectPkg} /></FullscreenModal>
    </div>
  );
}
