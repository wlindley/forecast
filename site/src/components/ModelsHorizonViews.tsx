import type { ReactElement } from "react";
import type {
  ModelsHorizonSummary,
  ModelsPayload,
  ModelsSkippedModel,
} from "../data/types";
import { aggregateLeaderboardByModel, formatHorizonLabel } from "./modelsLeaderboard";
import { StatusBadge } from "./StatusBadge";

export const COMPARE_HORIZON_VIEW = "compare";

export function ModelsHorizonSelector({
  horizons, selectedView, onSelectHorizon, onSelectCompare,
}: {
  readonly horizons: readonly ModelsHorizonSummary[];
  readonly selectedView: string;
  readonly onSelectHorizon: (h: ModelsHorizonSummary) => void;
  readonly onSelectCompare: () => void;
}): ReactElement | null {
  if (horizons.length === 0) return null;
  const compareActive = selectedView === COMPARE_HORIZON_VIEW;
  return (
    <div className="horizon-grid horizon-grid--4" role="group" aria-label="Model leaderboard horizon selector">
      {horizons.map((h) => {
        const active = selectedView === h.slug;
        return (
          <button
            key={h.slug} type="button"
            className={`horizon-card ${active ? "horizon-card--active" : ""}`}
            aria-pressed={active} data-horizon-card={h.slug}
            onClick={() => onSelectHorizon(h)}
          >
            <div className="horizon-card-top">
              <span className="horizon-card-title">{h.label}</span>
              <span className="pill pill--accent mono">{h.slug}</span>
              <StatusBadge status={h.status} />
            </div>
            <div className="horizon-card-model mono">
              {h.bestModelAlias ? `Leader: ${h.bestModelAlias}` : "Awaiting run"}
            </div>
            <div className="horizon-card-metrics meta">
              <span><strong className="mono">{h.modelCount}</strong> evaluated</span>
              {h.skippedCount > 0 && <span><strong className="mono">{h.skippedCount}</strong> skipped</span>}
            </div>
          </button>
        );
      })}
      <button
        type="button"
        className={`horizon-card ${compareActive ? "horizon-card--active" : ""}`}
        aria-pressed={compareActive} data-horizon-card={COMPARE_HORIZON_VIEW}
        onClick={onSelectCompare}
      >
        <div className="horizon-card-top">
          <span className="horizon-card-title">Compare Matrix</span>
          <span className="pill mono">{horizons.length}H</span>
        </div>
        <div className="horizon-card-model">Side-by-side horizons</div>
        <div className="horizon-card-metrics meta">
          <span>Balanced wQL &amp; limit skips</span>
        </div>
      </button>
    </div>
  );
}

export function SkippedModelsCard({
  skippedModels,
}: {
  readonly skippedModels: readonly ModelsSkippedModel[];
}): ReactElement | null {
  if (skippedModels.length === 0) return null;
  return (
    <section className="card card--compact" data-skipped-models="1">
      <details className="breakdown-details" style={{ marginTop: 0, paddingTop: 0, borderTop: 0 }}>
        <summary className="meta">
          <strong>{skippedModels.length} model{skippedModels.length === 1 ? "" : "s"} skipped</strong> for this horizon by <span className="mono">can_predict()</span> limits
        </summary>
        <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
          <table>
            <thead>
              <tr><th>Model</th><th>Kind</th><th>Horizon</th><th>Skip Reason</th></tr>
            </thead>
            <tbody>
              {skippedModels.map((s) => (
                <tr key={`${s.modelAlias}-${s.horizonSeconds}`}>
                  <td className="mono">{s.modelAlias}</td>
                  <td><span className="pill">{s.modelKind}</span></td>
                  <td className="mono">{formatHorizonLabel(s.horizonSeconds)}</td>
                  <td className="summary-cell">{s.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

interface MatrixCell {
  readonly wqlPct: number | null;
  readonly covPct: number | null;
  readonly isBest: boolean;
  readonly skippedReason: string | null;
}

export function ModelsCompareMatrixCard({
  horizons, payloadsBySlug,
}: {
  readonly horizons: readonly ModelsHorizonSummary[];
  readonly payloadsBySlug: Readonly<Record<string, ModelsPayload | null>>;
}): ReactElement {
  const byHorizon = new Map<string, Map<string, MatrixCell>>();
  const allAliases = new Set<string>();
  for (const h of horizons) {
    const payload = payloadsBySlug[h.slug];
    const cellMap = new Map<string, MatrixCell>();
    if (payload) {
      const rows = aggregateLeaderboardByModel(payload.leaderboard, payload.latestRun);
      const bestWql = rows.reduce<number | null>((best, r) => {
        if (r.normalizedPinballPct === null) return best;
        return best === null || r.normalizedPinballPct < best ? r.normalizedPinballPct : best;
      }, null);
      for (const r of rows) {
        allAliases.add(r.modelAlias);
        cellMap.set(r.modelAlias, {
          wqlPct: r.normalizedPinballPct, covPct: r.coveragePct,
          isBest: bestWql !== null && r.normalizedPinballPct !== null && Math.abs(r.normalizedPinballPct - bestWql) < 1e-9,
          skippedReason: null,
        });
      }
      for (const s of payload.skippedModels ?? payload.latestRun.skippedModels ?? []) {
        allAliases.add(s.modelAlias);
        if (!cellMap.has(s.modelAlias)) {
          cellMap.set(s.modelAlias, { wqlPct: null, covPct: null, isBest: false, skippedReason: s.reason });
        }
      }
    }
    byHorizon.set(h.slug, cellMap);
  }
  const sortedAliases = [...allAliases].sort((a, b) => a.localeCompare(b));

  return (
    <section className="card" data-compare-matrix="1">
      <div className="card-head">
        <h2>Cross-Horizon Model Comparison Matrix</h2>
        <span className="meta">Balanced wQL (%) &amp; coverage across all canonical horizons</span>
      </div>
      {sortedAliases.length === 0 ? (
        <p className="meta">Loading per-horizon model snapshots…</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                {horizons.map((h) => <th key={h.slug} className="num">{h.label} ({h.slug})</th>)}
              </tr>
            </thead>
            <tbody>
              {sortedAliases.map((alias) => (
                <tr key={alias}>
                  <td className="mono">{alias}</td>
                  {horizons.map((h) => {
                    const payload = payloadsBySlug[h.slug];
                    if (!payload) return <td key={h.slug} className="meta num">loading…</td>;
                    const cell = byHorizon.get(h.slug)?.get(alias);
                    if (!cell) return <td key={h.slug} className="meta num">—</td>;
                    if (cell.skippedReason) {
                      return (
                        <td key={h.slug} className="num" title={cell.skippedReason}>
                          <span className="pill pill--warn">skipped</span>
                        </td>
                      );
                    }
                    const wql = cell.wqlPct === null ? "n/a" : `${cell.wqlPct.toFixed(3)}%`;
                    const cov = cell.covPct === null ? "n/a" : `${cell.covPct.toFixed(2)}%`;
                    return (
                      <td key={h.slug} className={`mono num ${cell.isBest ? "num--strong" : ""}`}>
                        {cell.isBest && <span className="pill pill--ok" style={{ marginRight: "0.35rem" }}>best</span>}
                        {wql} <span className="meta">({cov})</span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
