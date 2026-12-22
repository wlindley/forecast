import { useState, type ReactElement } from "react";
import type {
  DataGranularityPayload,
  GranularityLevelBlock,
  GranularityMetricKey,
  GranularitySeriesRow,
  GranularitySourceBlock,
  GranularityWindowKey,
} from "../../data/granularityTypes";
import { formatLocalDateTime } from "../../data/timeFormat";
import { defaultNodeKey, resolveGranularityView, selectionToQuery, type GranularitySelection } from "../../pages/granularityState";
import { InspectorShell } from "../InspectorShell";
import type { OverlayAlign, OverlayScale, OverlaySeriesInput } from "../granularityChartModel";
import { filterAndSortRows, formatMetricValue, type MetricCol } from "../granularityFormat";
import { GranularityExplorerChart } from "./GranularityExplorerChart";
import {
  EXPLORER_PRESETS,
  EXPLORER_ROW_CAP,
  columnsForPreset,
  normalizeExplorerQuery,
  resolveExplorerPreset,
  type ExplorerPresetId,
} from "./dataModels";

function buildSeriesInput(
  source: GranularitySourceBlock | null,
  level: GranularityLevelBlock | null,
  key: string,
  win: GranularityWindowKey,
): OverlaySeriesInput | null {
  if (!source || !level || !key) return null;
  const trace = level.traces[key];
  if (!trace) return null;
  const row = level.windows[win]?.rows.find((r) => r.key === key);
  const label = row ? `${source.displayName} · ${row.label}` : `${source.displayName} · ${key}`;
  return { label, timezone: source.timezone, p50Kw: row?.metrics.p50 ?? null, values: trace };
}

function SelectField({
  label,
  ariaLabel,
  value,
  options,
  onChange,
}: {
  readonly label: string;
  readonly ariaLabel: string;
  readonly value: string;
  readonly options: readonly { readonly value: string; readonly label: string }[];
  readonly onChange: (v: string) => void;
}): ReactElement {
  return (
    <label className="filter-field">
      <span className="filter-label">{label}</span>
      <select className="select-clean" aria-label={ariaLabel} value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  );
}

function ExplorerSelectFields({
  sources,
  refSource,
  tgtSource,
  rows,
  selection,
  onUpdate,
}: {
  readonly sources: readonly GranularitySourceBlock[];
  readonly refSource: GranularitySourceBlock | null;
  readonly tgtSource: GranularitySourceBlock | null;
  readonly rows: readonly GranularitySeriesRow[];
  readonly selection: GranularitySelection;
  readonly onUpdate: (patch: Partial<GranularitySelection>) => void;
}): ReactElement {
  const sourceOpts = sources.map((s) => ({ value: s.sourceId, label: s.displayName }));
  return (
    <>
      {sources.length > 1 && <SelectField label="Ref Source" ariaLabel="Reference source" value={selection.refSrc} options={sourceOpts} onChange={(refSrc) => onUpdate({ refSrc })} />}
      {refSource && <SelectField label="Ref Level" ariaLabel="Reference level" value={selection.refLevel} options={refSource.levels.map((l) => ({ value: l.level, label: l.label }))} onChange={(refLevel) => onUpdate({ refLevel })} />}
      {sources.length > 1 && <SelectField label="Source" ariaLabel="Target source" value={selection.src} options={sourceOpts} onChange={(src) => onUpdate({ src })} />}
      {tgtSource && <SelectField label="Granularity" ariaLabel="Target granularity" value={selection.level} options={tgtSource.levels.map((l) => ({ value: l.level, label: l.label }))} onChange={(level) => onUpdate({ level })} />}
      {rows.length > 0 && <SelectField label="Entity" ariaLabel="Target series" value={selection.key} options={rows.map((r) => ({ value: r.key, label: `${r.label}${r.emb ? " (emb)" : ""}` }))} onChange={(key) => onUpdate({ key })} />}
    </>
  );
}

function ExplorerSegmentedFields({
  selection,
  onUpdate,
}: {
  readonly selection: GranularitySelection;
  readonly onUpdate: (patch: Partial<GranularitySelection>) => void;
}): ReactElement {
  return (
    <>
      <div className="seg-group" role="group" aria-label="Window">
        {(["7d", "30d"] as const).map((w) => (
          <button key={w} type="button" className={`seg-btn ${selection.win === w ? "active" : ""}`} aria-pressed={selection.win === w} onClick={() => onUpdate({ win: w })}>{w}</button>
        ))}
      </div>
      <div className="seg-group" role="group" aria-label="Scale">
        {([["p50", "÷p50"], ["zscore", "Z"], ["raw", "Raw"]] as const).map(([val, lbl]: readonly [OverlayScale, string]) => (
          <button key={val} type="button" className={`seg-btn ${selection.scale === val ? "active" : ""}`} aria-pressed={selection.scale === val} onClick={() => onUpdate({ scale: val })}>{lbl}</button>
        ))}
      </div>
      <div className="seg-group" role="group" aria-label="Alignment">
        {([["utc", "UTC"], ["local", "Local"]] as const).map(([val, lbl]: readonly [OverlayAlign, string]) => (
          <button key={val} type="button" className={`seg-btn ${selection.align === val ? "active" : ""}`} aria-pressed={selection.align === val} onClick={() => onUpdate({ align: val })}>{lbl}</button>
        ))}
      </div>
    </>
  );
}

function PhoneFilterSheet({ open, onClose, children }: { readonly open: boolean; readonly onClose: () => void; readonly children: ReactElement }): ReactElement | null {
  if (!open) return null;
  return (
    <div className="overlay-backdrop open" data-explorer-filter-sheet="1" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="sheet-panel" role="dialog" aria-modal="true" aria-label="Explorer filters">
        <div className="sheet-handle" aria-hidden="true" />
        <div className="sheet-header">
          <div className="sheet-title">Explorer Filters</div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close filters">✕</button>
        </div>
        <div className="sheet-body"><div className="filter-sheet-fields">{children}</div></div>
      </div>
    </div>
  );
}

function PresetTableHeader({
  cols,
  sortKey,
  sortDir,
  onToggleSort,
}: {
  readonly cols: readonly MetricCol[];
  readonly sortKey: GranularityMetricKey;
  readonly sortDir: "asc" | "desc";
  readonly onToggleSort: (k: GranularityMetricKey) => void;
}): ReactElement {
  return (
    <thead>
      <tr>
        <th className="col-pin">Series</th>
        {cols.map((c) => (
          <th key={c.key} className="r" title={c.tip}>
            <button type="button" className={`sort-btn ${sortKey === c.key ? "sort-btn--active" : ""}`} onClick={() => onToggleSort(c.key)}>
              {c.label}{sortKey === c.key ? (sortDir === "desc" ? " ↓" : " ↑") : ""}
            </button>
          </th>
        ))}
      </tr>
    </thead>
  );
}

function BreakdownTableBody({
  rows,
  cols,
  selectedKey,
  onSelectKey,
}: {
  readonly rows: readonly GranularitySeriesRow[];
  readonly cols: readonly MetricCol[];
  readonly selectedKey: string;
  readonly onSelectKey: (key: string) => void;
}): ReactElement {
  return (
    <tbody>
      {rows.map((r) => (
        <tr key={r.key} className={r.key === selectedKey ? "is-clickable selected" : "is-clickable"} data-breakdown-key={r.key} onClick={() => onSelectKey(r.key)}>
          <td className="col-pin">
            <button type="button" className="link-btn mono" onClick={(e) => { e.stopPropagation(); onSelectKey(r.key); }}>{r.label}</button>
            {r.emb && <> <span className="pill pill--warn">emb</span></>}
          </td>
          {cols.map((c) => <td key={c.key} className="r mono">{formatMetricValue(r.metrics[c.key], c.kind)}</td>)}
        </tr>
      ))}
    </tbody>
  );
}

function BreakdownHeaderAndFilters({
  levelLabel,
  preset,
  visibleCount,
  totalCount,
  search,
  hideEmbedded,
  hideNegativeMin,
  onPresetChange,
  onSearch,
  onHideEmbedded,
  onHideNegativeMin,
}: {
  readonly levelLabel: string;
  readonly preset: ExplorerPresetId;
  readonly visibleCount: number;
  readonly totalCount: number;
  readonly search: string;
  readonly hideEmbedded: boolean;
  readonly hideNegativeMin: boolean;
  readonly onPresetChange: (p: ExplorerPresetId) => void;
  readonly onSearch: (v: string) => void;
  readonly onHideEmbedded: (v: boolean) => void;
  readonly onHideNegativeMin: (v: boolean) => void;
}): ReactElement {
  return (
    <>
      <div className="card-header">
        <div className="seg-group" role="tablist" aria-label="Metric presets">
          {EXPLORER_PRESETS.map((p) => (
            <button key={p.id} type="button" className={`seg-btn ${preset === p.id ? "active" : ""}`} aria-pressed={preset === p.id} onClick={() => onPresetChange(p.id)}>{p.label}</button>
          ))}
        </div>
        <span className="card-meta">Showing {visibleCount} of {totalCount} ({levelLabel})</span>
      </div>
      <div className="inline-filters">
        <input type="search" className="domain-input" aria-label="Search series" placeholder="Search series…" value={search} onChange={(e) => onSearch(e.target.value)} />
        <label className="domain-check"><input type="checkbox" checked={hideEmbedded} onChange={(e) => onHideEmbedded(e.target.checked)} /> Hide embedded</label>
        <label className="domain-check"><input type="checkbox" checked={hideNegativeMin} onChange={(e) => onHideNegativeMin(e.target.checked)} /> Hide neg min</label>
      </div>
    </>
  );
}

function ExplorerBreakdownCard({
  level,
  windowKey,
  preset,
  selectedKey,
  showAll,
  onPresetChange,
  onToggleAll,
  onSelectKey,
}: {
  readonly level: GranularityLevelBlock;
  readonly windowKey: GranularityWindowKey;
  readonly preset: ExplorerPresetId;
  readonly selectedKey: string;
  readonly showAll: boolean;
  readonly onPresetChange: (p: ExplorerPresetId) => void;
  readonly onToggleAll: () => void;
  readonly onSelectKey: (key: string) => void;
}): ReactElement {
  const [search, setSearch] = useState("");
  const [hideEmbedded, setHideEmbedded] = useState(true);
  const [hideNegativeMin, setHideNegativeMin] = useState(false);
  const [sort, setSort] = useState<{ readonly key: GranularityMetricKey; readonly dir: "asc" | "desc" }>({ key: "r1hUp", dir: "desc" });
  const cols = columnsForPreset(preset);
  const filtered = filterAndSortRows(level.windows[windowKey]?.rows ?? [], { search, minP50: null, minCompPct: null, hideEmbedded, hideNegativeMin, sortKey: sort.key, sortDir: sort.dir });
  const visible = showAll ? filtered : filtered.slice(0, EXPLORER_ROW_CAP);
  const toggleSort = (k: GranularityMetricKey): void => setSort((s) => (s.key === k ? { key: k, dir: s.dir === "desc" ? "asc" : "desc" } : { key: k, dir: "desc" }));
  return (
    <section className="card">
      <BreakdownHeaderAndFilters levelLabel={level.label} preset={preset} visibleCount={visible.length} totalCount={filtered.length} search={search} hideEmbedded={hideEmbedded} hideNegativeMin={hideNegativeMin} onPresetChange={onPresetChange} onSearch={setSearch} onHideEmbedded={setHideEmbedded} onHideNegativeMin={setHideNegativeMin} />
      <div className="qtable-wrap">
        <table className="qtable">
          <PresetTableHeader cols={cols} sortKey={sort.key} sortDir={sort.dir} onToggleSort={toggleSort} />
          <BreakdownTableBody rows={visible} cols={cols} selectedKey={selectedKey} onSelectKey={onSelectKey} />
        </table>
      </div>
      {filtered.length > EXPLORER_ROW_CAP && <div className="table-footer-bar"><button type="button" className="chip-toggle" onClick={onToggleAll}>{showAll ? `Show top ${EXPLORER_ROW_CAP}` : `Show all (${filtered.length})`}</button></div>}
    </section>
  );
}

function SeriesDossierBody({ row, hasTrace }: { readonly row: GranularitySeriesRow | null; readonly hasTrace: boolean }): ReactElement {
  if (!row) return <div className="insp-section"><p className="meta">Select any series row to inspect all 18 native 5m metrics.</p></div>;
  return (
    <>
      <div className="insp-section">
        <div className="insp-row-head"><strong className="mono">{row.label}</strong><span className={`pill ${row.emb ? "pill--warn" : "pill--accent"}`}>{row.emb ? "Embedded" : row.key}</span></div>
        <div className="insp-meta-line">Active: {row.actMin === row.actMax ? row.actMin : `${row.actMin}–${row.actMax}`} · Min: {formatMetricValue(row.min, "kw")} kW · {hasTrace ? "1h trace loaded" : "trace omitted"}</div>
      </div>
      {EXPLORER_PRESETS.map((group) => (
        <div key={group.id} className="insp-section">
          <div className="card-title insp-section-title">{group.label}</div>
          <div className="insp-kv-grid">
            {columnsForPreset(group.id).map((col) => (
              <div key={col.key} className="insp-kv"><div className="insp-k">{col.label}</div><div className="insp-v">{formatMetricValue(row.metrics[col.key], col.kind)}</div></div>
            ))}
          </div>
        </div>
      ))}
    </>
  );
}

function nextSelectionPatch(
  selection: GranularitySelection,
  patch: Partial<GranularitySelection>,
  sources: readonly GranularitySourceBlock[],
  tgtSource: GranularitySourceBlock | null,
): GranularitySelection {
  const next: GranularitySelection = { ...selection, ...patch };
  if (patch.refSrc !== undefined && patch.refLevel === undefined) {
    const nextRef = sources.find((s) => s.sourceId === patch.refSrc) ?? null;
    const refLevel = nextRef?.levels.find((l) => l.level === nextRef.defaultLevel)?.level ?? nextRef?.levels[0]?.level ?? "";
    return { ...next, refLevel };
  }
  if (patch.src !== undefined && patch.level === undefined) {
    const nextTgt = sources.find((s) => s.sourceId === patch.src) ?? null;
    const nextLvl = nextTgt?.levels.find((l) => l.level === nextTgt.defaultLevel) ?? nextTgt?.levels[0] ?? null;
    return { ...next, level: nextLvl?.level ?? "", key: defaultNodeKey(nextLvl, next.win) };
  }
  if (patch.level !== undefined && patch.key === undefined && tgtSource) {
    const nextLvl = tgtSource.levels.find((l) => l.level === patch.level) ?? null;
    return { ...next, key: defaultNodeKey(nextLvl, next.win) };
  }
  return next;
}

function ExplorerTopBars({
  refLabel,
  targetLabel,
  selection,
  controls,
  filtersOpen,
  onOpenFilters,
  onCloseFilters,
  onExpand,
}: {
  readonly refLabel: string;
  readonly targetLabel: string;
  readonly selection: GranularitySelection;
  readonly controls: ReactElement;
  readonly filtersOpen: boolean;
  readonly onOpenFilters: () => void;
  readonly onCloseFilters: () => void;
  readonly onExpand: () => void;
}): ReactElement {
  return (
    <>
      <div className="explorer-summary-bar phone-only-flex">
        <span className="explorer-summary-text">{refLabel} vs <strong>{targetLabel}</strong> · {selection.win} · {selection.scale} · {selection.align}</span>
        <button type="button" className="expand-btn" onClick={onOpenFilters}>Filters ▾</button>
      </div>
      <div className="laptop-filter-bar"><div className="filter-cluster">{controls}</div><button type="button" className="expand-btn" onClick={onExpand}>⤢ Expand</button></div>
      <PhoneFilterSheet open={filtersOpen} onClose={onCloseFilters}>{controls}</PhoneFilterSheet>
    </>
  );
}

export function GranularityExplorerPanel({
  data,
  query,
  timeZone,
  onQueryChange,
  onScrubLockChange,
}: {
  readonly data: DataGranularityPayload;
  readonly query: Readonly<Record<string, string>>;
  readonly timeZone?: string;
  readonly onQueryChange: (patch: Readonly<Record<string, string | null>>) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}): ReactElement {
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [mobileInspOpen, setMobileInspOpen] = useState(false);
  const [fsOpen, setFsOpen] = useState(false);
  const { refSource, tgtSource, refLevelBlock, tgtLevelBlock, selection, fallbackNotice } = resolveGranularityView(data, normalizeExplorerQuery(query));
  const rows = tgtLevelBlock?.windows[selection.win]?.rows ?? [];
  const selectedRow = rows.find((r) => r.key === selection.key) ?? rows[0] ?? null;
  const handleUpdate = (patch: Partial<GranularitySelection>): void => onQueryChange({ ...selectionToQuery(nextSelectionPatch(selection, patch, data.sources, tgtSource)), tab: "explorer" });
  const controls = <><ExplorerSelectFields sources={data.sources} refSource={refSource} tgtSource={tgtSource} rows={rows} selection={selection} onUpdate={handleUpdate} /><ExplorerSegmentedFields selection={selection} onUpdate={handleUpdate} /></>;
  const attrs = data.sources.map((s) => s.attribution).filter(Boolean).join(" · ");
  return (
    <div className="stack">
      <ExplorerTopBars refLabel={refLevelBlock?.label ?? "Ref"} targetLabel={selectedRow?.label ?? selection.key} selection={selection} controls={controls} filtersOpen={filtersOpen} onOpenFilters={() => setFiltersOpen(true)} onCloseFilters={() => setFiltersOpen(false)} onExpand={() => setFsOpen(true)} />
      {fallbackNotice && <p className="meta" data-fallback-notice="1">{fallbackNotice}</p>}
      <div className="bench-grid">
        <div className="bench-main">
          <GranularityExplorerChart grid={data.traceGrid} windowKey={selection.win} refSeries={buildSeriesInput(refSource, refLevelBlock, defaultNodeKey(refLevelBlock, selection.win), selection.win)} tgtSeries={buildSeriesInput(tgtSource, tgtLevelBlock, selection.key, selection.win)} scale={selection.scale} align={selection.align} fullscreenOpen={fsOpen} onFullscreenChange={setFsOpen} onScrubLockChange={onScrubLockChange} />
          {tgtLevelBlock && <ExplorerBreakdownCard level={tgtLevelBlock} windowKey={selection.win} preset={resolveExplorerPreset(query.preset)} selectedKey={selection.key} showAll={query.all === "1"} onPresetChange={(p) => onQueryChange({ preset: p })} onToggleAll={() => onQueryChange({ all: query.all === "1" ? null : "1" })} onSelectKey={(k) => { handleUpdate({ key: k }); setMobileInspOpen(true); }} />}
        </div>
        <InspectorShell title="Series Dossier" badge={selectedRow ? <span className="pill pill--accent mono">{selectedRow.key}</span> : null} mobileOpen={mobileInspOpen} onCloseMobile={() => setMobileInspOpen(false)}>
          <SeriesDossierBody row={selectedRow} hasTrace={Boolean(selectedRow && tgtLevelBlock?.traces[selectedRow.key])} />
        </InspectorShell>
      </div>
      <p className="meta">Anchored {formatLocalDateTime(data.anchorUtc, timeZone)} · Aggregates &amp; public grid nodes only{attrs ? ` · ${attrs}` : ""}</p>
    </div>
  );
}
