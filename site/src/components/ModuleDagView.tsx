/**
 * Layer-band SVG module DAG visualization with violating-edge highlights.
 *
 * User docs:
 *   Renders repository packages arranged in horizontal architectural layer
 *   bands (foundations at Band 0 bottom, higher layers above). Clean
 *   cross-package imports appear in accent blue; layer violations, deep
 *   imports, cycles, and thin-entrypoint violations are highlighted in red
 *   both in the SVG and in a companion violating-edges table.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Zero third-party layout libraries; all
 *   SVG strokes/fills reference `:root` CSS custom properties.
 */
import type { ReactElement } from "react";
import type { DagEdge, DagPackageSummary, ModuleDagSummary } from "../data/types";

interface BoxPos {
  readonly pkg: DagPackageSummary;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

const MIN_SVG_W = 720;
const BOX_W = 132;
const BOX_H = 42;
const BOX_GAP = 18;
const BAND_H = 88;
const LABEL_GUTTER = 36;
const PAD_X = 20;
const PAD_Y = 24;

function layoutPackages(
  packages: readonly DagPackageSummary[],
): { readonly boxes: readonly BoxPos[]; readonly width: number; readonly height: number } {
  const bands = [...new Set(packages.map((p) => p.layerBand))].sort((a, b) => b - a);
  const maxCols = Math.max(1, ...bands.map((band) => packages.filter((p) => p.layerBand === band).length));
  const width = Math.max(MIN_SVG_W, LABEL_GUTTER + PAD_X * 2 + maxCols * (BOX_W + BOX_GAP));
  const usableW = width - LABEL_GUTTER - PAD_X * 2;
  const boxes: BoxPos[] = [];
  bands.forEach((band, rowIdx) => {
    const items = packages.filter((p) => p.layerBand === band).sort((a, b) => a.name.localeCompare(b.name));
    const step = usableW / Math.max(1, items.length);
    items.forEach((pkg, colIdx) => {
      const cx = LABEL_GUTTER + PAD_X + step * (colIdx + 0.5);
      boxes.push({ pkg, x: cx - BOX_W / 2, y: PAD_Y + rowIdx * BAND_H, w: BOX_W, h: BOX_H });
    });
  });
  return { boxes, width, height: Math.max(120, PAD_Y * 2 + Math.max(1, bands.length) * BAND_H - 22) };
}

function edgePath(src: BoxPos, dst: BoxPos): string {
  const sx = src.x + src.w / 2;
  const dx = dst.x + dst.w / 2;
  if (src.y === dst.y) {
    // Same-band edge: arc cleanly above the band so it never crosses sibling boxes.
    const arcY = Math.max(6, src.y - 24);
    return `M ${sx} ${src.y} Q ${(sx + dx) / 2} ${arcY}, ${dx} ${dst.y}`;
  }
  if (src.y > dst.y) {
    // Upward violating edge (lower band -> higher band): leave top, enter bottom.
    const y1 = src.y;
    const y2 = dst.y + dst.h;
    const midY = (y1 + y2) / 2;
    return `M ${sx} ${y1} C ${sx} ${midY}, ${dx} ${midY}, ${dx} ${y2}`;
  }
  const y1 = src.y + src.h;
  const y2 = dst.y;
  const midY = (y1 + y2) / 2;
  const skipOffset = y2 - y1 > BAND_H ? (sx <= dx ? -28 : 28) : 0;
  return `M ${sx} ${y1} C ${sx + skipOffset} ${midY}, ${dx + skipOffset} ${midY}, ${dx} ${y2}`;
}

interface PkgEdge {
  readonly key: string;
  readonly from: string;
  readonly to: string;
  readonly count: number;
  readonly violating: boolean;
}

function summarizePackageEdges(edges: readonly DagEdge[]): readonly PkgEdge[] {
  const map = new Map<string, { from: string; to: string; count: number; violating: boolean }>();
  for (const e of edges) {
    if (!e.crossPackage) continue;
    const key = `${e.sourcePackage}->${e.targetPackage}`;
    const prev = map.get(key);
    const bad = e.violationKinds.length > 0;
    if (prev) {
      prev.count += 1;
      prev.violating = prev.violating || bad;
    } else {
      map.set(key, { from: e.sourcePackage, to: e.targetPackage, count: 1, violating: bad });
    }
  }
  return [...map.entries()].map(([key, v]) => ({ key, ...v })).sort((a, b) => Number(a.violating) - Number(b.violating));
}

export function ModuleDagView({ dag }: { readonly dag: ModuleDagSummary }): ReactElement {
  const { boxes, width, height } = layoutPackages(dag.packages);
  const posMap = new Map(boxes.map((b) => [b.pkg.name, b]));
  const pkgEdges = summarizePackageEdges(dag.edges);
  const violatingEdges = dag.edges.filter((e) => e.violationKinds.length > 0);
  const bands = [...new Set(dag.packages.map((p) => p.layerBand))].sort((a, b) => b - a);
  return (
    <section className="card">
      <div className="card-head">
        <h2>Module DAG &amp; Layer Boundaries</h2>
        <span className="meta">{dag.nodes.length} modules · {dag.edges.length} edges · {violatingEdges.length} violating</span>
      </div>
      <div className="dag-wrap">
        <svg className="dag-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Package layer DAG">
          <defs>
            <marker id="dag-arrow-ok" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
            </marker>
            <marker id="dag-arrow-err" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--err)" />
            </marker>
          </defs>
          {bands.map((band, idx) => (
            <text key={`band-${band}`} x={8} y={PAD_Y + idx * BAND_H + 24} fontSize="10" fill="var(--muted)">B{band}</text>
          ))}
          {pkgEdges.map((pe) => {
            const src = posMap.get(pe.from);
            const dst = posMap.get(pe.to);
            if (!src || !dst) return null;
            return (
              <path
                key={pe.key}
                data-violating-edge={pe.violating ? "true" : "false"}
                d={edgePath(src, dst)}
                fill="none"
                stroke={pe.violating ? "var(--err)" : "var(--accent)"}
                strokeWidth={pe.violating ? "2.2" : "1.5"}
                strokeDasharray={pe.violating ? "5 3" : undefined}
                markerEnd={pe.violating ? "url(#dag-arrow-err)" : "url(#dag-arrow-ok)"}
              >
                <title>{`${pe.from} -> ${pe.to} (${pe.count} edge${pe.count === 1 ? "" : "s"}${pe.violating ? ", VIOLATION" : ""})`}</title>
              </path>
            );
          })}
          {boxes.map((b) => (
            <g key={b.pkg.name}>
              <rect x={b.x} y={b.y} width={b.w} height={b.h} rx="6" fill="var(--panel-alt)" stroke="var(--border)" strokeWidth="1.2" />
              <text x={b.x + b.w / 2} y={b.y + 18} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text)">{b.pkg.name}</text>
              <text x={b.x + b.w / 2} y={b.y + 33} textAnchor="middle" fontSize="9" fill="var(--muted)">{b.pkg.moduleCount} mods</text>
            </g>
          ))}
        </svg>
      </div>
      {violatingEdges.length === 0 ? (
        <p className="meta">Zero violating import edges detected.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Source Module</th><th>Target Module</th><th>Violations</th></tr>
            </thead>
            <tbody>
              {violatingEdges.map((edge) => (
                <tr key={`${edge.source}->${edge.target}`}>
                  <td className="mono">{edge.source}</td>
                  <td className="mono">{edge.target}</td>
                  <td>
                    {edge.violationKinds.map((kind) => (
                      <span key={kind} className="badge badge--error badge-gap">{kind}</span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
