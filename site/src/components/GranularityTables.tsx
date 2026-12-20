import { useState, type ReactElement } from "react";
import type {
  GranularityLevelBlock,
  GranularityMetricKey,
  GranularityWindowKey,
  MetricTriplet,
} from "../data/granularityTypes";
import { filterAndSortRows, formatMetricValue, GRANULARITY_COLUMNS, type MetricCol } from "./granularityFormat";

function TripletCell({ triplet, kind, showRange }: { readonly triplet: MetricTriplet; readonly kind: MetricCol["kind"]; readonly showRange: boolean }): ReactElement {
  return (
    <td className="num">
      <div className="num--strong">{formatMetricValue(triplet[0], kind)}</div>
      {showRange && triplet[1] !== null && triplet[2] !== null && (
        <div className="gran-sub">{formatMetricValue(triplet[1], kind)}–{formatMetricValue(triplet[2], kind)}</div>
      )}
    </td>
  );
}

export function GranularityOverviewTable({
  refSourceName, refLevel, tgtSourceName, tgtLevels, windowKey, selectedLevel, onSelectLevel,
}: {
  readonly refSourceName: string;
  readonly refLevel: GranularityLevelBlock | null;
  readonly tgtSourceName: string;
  readonly tgtLevels: readonly GranularityLevelBlock[];
  readonly windowKey: GranularityWindowKey;
  readonly selectedLevel: string;
  readonly onSelectLevel: (level: string) => void;
}): ReactElement {
  const refWin = refLevel?.windows[windowKey];
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Metrics by Granularity ({windowKey} native 5m)</h2>
          <p className="meta">Median across eligible series (with p10–p90 spread below). Click a target granularity to inspect its breakdown.</p>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Granularity</th>
              <th>Eligible</th>
              {GRANULARITY_COLUMNS.map((c) => <th key={c.key} className="num" title={c.tip}>{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {refLevel && refWin && (
              <tr className="gran-row-ref" data-overview-row="ref">
                <td>
                  <strong>{refSourceName} · {refLevel.label}</strong>{" "}
                  <span className="pill pill--accent">Ref</span>
                </td>
                <td className="num">{refWin.overview.eligible}/{refWin.overview.total}</td>
                {GRANULARITY_COLUMNS.map((c) => (
                  <TripletCell key={c.key} triplet={refWin.overview.metrics[c.key]} kind={c.kind} showRange={refWin.overview.eligible > 1} />
                ))}
              </tr>
            )}
            {tgtLevels.map((lvl) => {
              const win = lvl.windows[windowKey];
              if (!win) return null;
              const active = lvl.level === selectedLevel;
              const ov = win.overview;
              const exclTip = `Incomplete: ${ov.incomplete}, p50 ≤ 0: ${ov.negP50}, Embedded: ${ov.embedded}`;
              return (
                <tr key={lvl.level} className={`row--clickable ${active ? "row--selected" : ""}`} data-overview-level={lvl.level} onClick={() => onSelectLevel(lvl.level)}>
                  <td>
                    <button type="button" className="link-btn" onClick={() => onSelectLevel(lvl.level)}>
                      {tgtSourceName} · {lvl.label}
                    </button>{" "}
                    <span className={`pill ${lvl.guarded ? "pill--ok" : "pill--warn"}`}>{lvl.guarded ? "guarded" : "unguarded"}</span>
                  </td>
                  <td className="num" title={exclTip}>{ov.eligible}/{ov.total}</td>
                  {GRANULARITY_COLUMNS.map((c) => (
                    <TripletCell key={c.key} triplet={ov.metrics[c.key]} kind={c.kind} showRange={ov.eligible > 1} />
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function GranularityBreakdownTable({
  level, windowKey, selectedKey, onSelectKey,
}: {
  readonly level: GranularityLevelBlock;
  readonly windowKey: GranularityWindowKey;
  readonly selectedKey: string;
  readonly onSelectKey: (key: string) => void;
}): ReactElement {
  const [search, setSearch] = useState("");
  const [minP50Text, setMinP50Text] = useState("");
  const [minCompText, setMinCompText] = useState("");
  const [hideEmbedded, setHideEmbedded] = useState(true);
  const [hideNegativeMin, setHideNegativeMin] = useState(false);
  const [sortKey, setSortKey] = useState<GranularityMetricKey>("r1hUp");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const rawRows = level.windows[windowKey]?.rows ?? [];
  const minP50 = minP50Text.trim() !== "" && Number.isFinite(Number(minP50Text)) ? Number(minP50Text) : null;
  const minCompPct = minCompText.trim() !== "" && Number.isFinite(Number(minCompText)) ? Number(minCompText) : null;
  const rows = filterAndSortRows(rawRows, { search, minP50, minCompPct, hideEmbedded, hideNegativeMin, sortKey, sortDir });
  const toggleSort = (k: GranularityMetricKey): void => {
    if (k === sortKey) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else { setSortKey(k); setSortDir("desc"); }
  };
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Granularity Breakdown — {level.label} ({windowKey})</h2>
          <p className="meta">Showing {rows.length} of {rawRows.length} series. Click any row to plot it in the overlay chart above.</p>
        </div>
        <div className="filter-bar">
          <input type="search" className="gran-input" aria-label="Search nodes" placeholder="Search node…" value={search} onChange={(e) => setSearch(e.target.value)} />
          <input type="number" className="gran-input gran-input--num" aria-label="Min p50 kW" placeholder="Min p50 kW" value={minP50Text} onChange={(e) => setMinP50Text(e.target.value)} />
          <input type="number" className="gran-input gran-input--num" aria-label="Min complete percent" placeholder="Min comp %" value={minCompText} onChange={(e) => setMinCompText(e.target.value)} />
          <label className="gran-check"><input type="checkbox" checked={hideEmbedded} onChange={(e) => setHideEmbedded(e.target.checked)} /> Hide embedded</label>
          <label className="gran-check"><input type="checkbox" checked={hideNegativeMin} onChange={(e) => setHideNegativeMin(e.target.checked)} /> Hide negative min</label>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Series</th>
              <th className="num">Active</th>
              {GRANULARITY_COLUMNS.map((c) => (
                <th key={c.key} className="num" title={c.tip}>
                  <button type="button" className={`sort-btn ${sortKey === c.key ? "sort-btn--active" : ""}`} onClick={() => toggleSort(c.key)}>
                    {c.label}{sortKey === c.key ? (sortDir === "desc" ? " ↓" : " ↑") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className={`row--clickable ${r.key === selectedKey ? "row--selected" : ""}`} data-breakdown-key={r.key} onClick={() => onSelectKey(r.key)}>
                <td>
                  <button type="button" className="link-btn" onClick={() => onSelectKey(r.key)}>{r.label}</button>{" "}
                  {r.emb && <span className="pill pill--warn">emb</span>}
                </td>
                <td className="num">{r.actMin === r.actMax ? r.actMin : `${r.actMin}–${r.actMax}`}</td>
                {GRANULARITY_COLUMNS.map((c) => <td key={c.key} className="num">{formatMetricValue(r.metrics[c.key], c.kind)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
