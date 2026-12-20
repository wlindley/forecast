import { useState, type ReactElement } from "react";
import { GranularityOverlayChart } from "../components/GranularityOverlayChart";
import { GranularityBreakdownTable, GranularityOverviewTable } from "../components/GranularityTables";
import { StatusBadge } from "../components/StatusBadge";
import type { OverlayAlign, OverlayScale, OverlaySeriesInput } from "../components/granularityChartModel";
import type {
  DataGranularityPayload,
  GranularityLevelBlock,
  GranularitySourceBlock,
  GranularityWindowKey,
} from "../data/granularityTypes";
import { parseDataGranularityPayload } from "../data/granularityValidator";
import { formatLocalDateTime } from "../data/timeFormat";
import {
  defaultNodeKey,
  resolveGranularityView,
  selectionToQuery,
  type GranularitySelection,
} from "./granularityState";
import type { PageProps } from "./pageProps";

function safeGranularityPayload(raw: Readonly<Record<string, unknown>> | undefined): DataGranularityPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseDataGranularityPayload(raw);
  } catch {
    return null;
  }
}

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

function GranularityControls({
  refSource, tgtSource, tgtLevelBlock, selection, onUpdate,
}: {
  readonly refSource: GranularitySourceBlock | null;
  readonly tgtSource: GranularitySourceBlock | null;
  readonly tgtLevelBlock: GranularityLevelBlock | null;
  readonly selection: GranularitySelection;
  readonly onUpdate: (patch: Partial<GranularitySelection>) => void;
}): ReactElement {
  const rows = tgtLevelBlock?.windows[selection.win]?.rows ?? [];
  return (
    <div className="gran-controls">
      {refSource && (
        <label className="gran-field">
          <span className="filter-label">Reference ({refSource.displayName})</span>
          <select className="gran-select" aria-label="Reference level" value={selection.refLevel} onChange={(e) => onUpdate({ refLevel: e.target.value })}>
            {refSource.levels.map((l) => <option key={l.level} value={l.level}>{l.label}</option>)}
          </select>
        </label>
      )}
      {tgtSource && (
        <label className="gran-field">
          <span className="filter-label">Target Granularity ({tgtSource.displayName})</span>
          <select className="gran-select" aria-label="Target granularity" value={selection.level} onChange={(e) => onUpdate({ level: e.target.value })}>
            {tgtSource.levels.map((l) => <option key={l.level} value={l.level}>{l.label}</option>)}
          </select>
        </label>
      )}
      {rows.length > 0 && (
        <label className="gran-field">
          <span className="filter-label">Target Series</span>
          <select className="gran-select" aria-label="Target series" value={selection.key} onChange={(e) => onUpdate({ key: e.target.value })}>
            {rows.map((r) => <option key={r.key} value={r.key}>{r.label}{r.emb ? " (emb)" : ""}</option>)}
          </select>
        </label>
      )}
      <div className="gran-field">
        <span className="filter-label">Window</span>
        <div className="segmented" role="group" aria-label="Window">
          {(["7d", "30d"] as const).map((w) => (
            <button key={w} type="button" className={`seg-btn ${selection.win === w ? "seg-btn--active" : ""}`} aria-pressed={selection.win === w} onClick={() => onUpdate({ win: w })}>{w}</button>
          ))}
        </div>
      </div>
      <div className="gran-field">
        <span className="filter-label">Scale</span>
        <div className="segmented" role="group" aria-label="Scale">
          {([["p50", "÷ p50"], ["zscore", "Z-score"], ["raw", "Raw kW"]] as const).map(([val, lbl]: readonly [OverlayScale, string]) => (
            <button key={val} type="button" className={`seg-btn ${selection.scale === val ? "seg-btn--active" : ""}`} aria-pressed={selection.scale === val} onClick={() => onUpdate({ scale: val })}>{lbl}</button>
          ))}
        </div>
      </div>
      <div className="gran-field">
        <span className="filter-label">Alignment</span>
        <div className="segmented" role="group" aria-label="Time alignment">
          {([["utc", "UTC"], ["local", "Local Time"]] as const).map(([val, lbl]: readonly [OverlayAlign, string]) => (
            <button key={val} type="button" className={`seg-btn ${selection.align === val ? "seg-btn--active" : ""}`} aria-pressed={selection.align === val} onClick={() => onUpdate({ align: val })}>{lbl}</button>
          ))}
        </div>
      </div>
    </div>
  );
}

export function DataGranularityPage({ entry, snapshot, timeZone, query, onQueryChange }: PageProps): ReactElement {
  const [localQuery, setLocalQuery] = useState<Readonly<Record<string, string>>>({});
  const data = safeGranularityPayload(snapshot?.payload);

  if (!snapshot || !data || data.sources.length === 0) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">{entry.summary || "Awaiting first Data Granularity snapshot from agents-vm."}</p>
      </section>
    );
  }

  const effectiveQuery = onQueryChange ? (query ?? {}) : { ...(query ?? {}), ...localQuery };
  const view = resolveGranularityView(data, effectiveQuery);
  const { refSource, tgtSource, refLevelBlock, tgtLevelBlock, selection, fallbackNotice } = view;
  const refKey = defaultNodeKey(refLevelBlock, selection.win);
  const refSeries = buildSeriesInput(refSource, refLevelBlock, refKey, selection.win);
  const tgtSeries = buildSeriesInput(tgtSource, tgtLevelBlock, selection.key, selection.win);
  const attributions = data.sources.map((s) => s.attribution).filter((a) => a.length > 0);
  const anchorLabel = formatLocalDateTime(data.anchorUtc, timeZone);

  const handleUpdate = (patch: Partial<GranularitySelection>): void => {
    let next: GranularitySelection = { ...selection, ...patch };
    if (patch.level !== undefined && patch.key === undefined && tgtSource) {
      const nextLvl = tgtSource.levels.find((l) => l.level === patch.level) ?? null;
      next = { ...next, key: defaultNodeKey(nextLvl, next.win) };
    }
    const nextQuery = selectionToQuery(next);
    if (onQueryChange) onQueryChange(nextQuery);
    else setLocalQuery(nextQuery);
  };

  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>{entry.title}</h2>
            <p className="meta">
              Anchored {anchorLabel} · {snapshot.summary} · Aggregates &amp; public grid nodes only (no household IDs)
            </p>
          </div>
          <StatusBadge status={snapshot.status} />
        </div>
        <GranularityControls refSource={refSource} tgtSource={tgtSource} tgtLevelBlock={tgtLevelBlock} selection={selection} onUpdate={handleUpdate} />
        {fallbackNotice && <p className="meta" data-fallback-notice="1">{fallbackNotice}</p>}
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2>Load Overlay ({selection.win} · 1h traces)</h2>
            <p className="meta">Normalized time-series comparison over the same anchor window; metrics tables below use exact native 5-minute resolution.</p>
          </div>
        </div>
        {!tgtSeries && selection.key && <p className="meta">Hourly trace omitted for {selection.key} to stay within the snapshot size budget.</p>}
        <GranularityOverlayChart grid={data.traceGrid} windowKey={selection.win} refSeries={refSeries} tgtSeries={tgtSeries} scale={selection.scale} align={selection.align} />
      </section>

      <GranularityOverviewTable
        refSourceName={refSource?.displayName ?? "Reference"}
        refLevel={refLevelBlock}
        tgtSourceName={tgtSource?.displayName ?? "Target"}
        tgtLevels={tgtSource?.levels ?? []}
        windowKey={selection.win}
        selectedLevel={selection.level}
        onSelectLevel={(level) => handleUpdate({ level })}
      />

      {tgtLevelBlock && (
        <GranularityBreakdownTable
          level={tgtLevelBlock}
          windowKey={selection.win}
          selectedKey={selection.key}
          onSelectKey={(key) => handleUpdate({ key })}
        />
      )}

      {attributions.length > 0 && (
        <section className="card card--compact">
          <p className="meta">{attributions.join(" · ")}</p>
        </section>
      )}
    </div>
  );
}
