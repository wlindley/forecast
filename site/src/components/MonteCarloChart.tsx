import { useState, type ReactElement } from "react";
import type { ModelsMetricQuantiles, ModelsMonteCarloDistribution } from "../data/types";

const SVG_W = 420;
const PAD_L = 112;
const PAD_R = 16;
const PAD_T = 20;
const PAD_B = 26;
const ROW_H = 34;

export function slaBadgeClass(passRatePct: number): string {
  if (passRatePct >= 95) return "pill pill--ok";
  if (passRatePct >= 80) return "pill pill--warn";
  return "pill pill--err";
}

interface WhiskerItem {
  readonly key: string;
  readonly label: string;
  readonly quantiles: ModelsMetricQuantiles;
}

interface CombinedMcRow {
  readonly modelAlias: string;
  readonly slaPassCount: number;
  readonly trialCount: number;
  readonly slaPassRatePct: number;
  readonly slaTargetCoveragePct: number;
  readonly wql: ModelsMetricQuantiles;
  readonly coverage: ModelsMetricQuantiles;
}

function meanOpt(vals: readonly (number | null)[]): number | null {
  const valid = vals.filter((v): v is number => v !== null);
  return valid.length === 0 ? null : valid.reduce((a, b) => a + b, 0) / valid.length;
}

function combineQuantiles(list: readonly ModelsMetricQuantiles[]): ModelsMetricQuantiles {
  return {
    nValid: list.reduce((a, q) => a + q.nValid, 0),
    mean: meanOpt(list.map((q) => q.mean)),
    std: meanOpt(list.map((q) => q.std)),
    min: meanOpt(list.map((q) => q.min)),
    p05: meanOpt(list.map((q) => q.p05)),
    p50: meanOpt(list.map((q) => q.p50)),
    p95: meanOpt(list.map((q) => q.p95)),
    max: meanOpt(list.map((q) => q.max)),
  };
}

export function aggregateMonteCarloByModel(
  distributions: readonly ModelsMonteCarloDistribution[],
): readonly CombinedMcRow[] {
  const byModel = new Map<string, ModelsMonteCarloDistribution[]>();
  for (const d of distributions) {
    const list = byModel.get(d.modelAlias) ?? [];
    list.push(d);
    byModel.set(d.modelAlias, list);
  }
  return [...byModel.entries()].map(([modelAlias, items]) => {
    const slaPassCount = items.reduce((a, d) => a + d.slaPassCount, 0);
    const trialCount = items.reduce((a, d) => a + d.trialCount, 0);
    const slaPassRatePct = items.reduce((a, d) => a + d.slaPassRatePct, 0) / items.length;
    return {
      modelAlias,
      slaPassCount,
      trialCount,
      slaPassRatePct,
      slaTargetCoveragePct: items[0].slaTargetCoveragePct,
      wql: combineQuantiles(items.map((d) => d.normalizedPinballPct)),
      coverage: combineQuantiles(items.map((d) => d.coveragePct)),
    };
  });
}

function collectBounds(items: readonly WhiskerItem[], refValue?: number): readonly [number, number] {
  const vals: number[] = [];
  for (const item of items) {
    for (const v of [item.quantiles.min, item.quantiles.p05, item.quantiles.p50, item.quantiles.p95, item.quantiles.max]) {
      if (v !== null) vals.push(v);
    }
  }
  if (refValue !== undefined) vals.push(refValue);
  if (vals.length === 0) return [0, 1];
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const span = rawMax - rawMin;
  const pad = span > 0 ? span * 0.08 : Math.max(0.1, Math.abs(rawMax) * 0.1);
  return [rawMin >= 0 ? Math.max(0, rawMin - pad) : rawMin - pad, rawMax + pad];
}

function buildTooltip(label: string, q: ModelsMetricQuantiles, digits: number, suffix: string): string {
  const f = (v: number | null): string => (v === null ? "n/a" : `${v.toFixed(digits)}${suffix}`);
  return `${label} (n=${q.nValid}): min ${f(q.min)} · p05 ${f(q.p05)} · p50 ${f(q.p50)} · p95 ${f(q.p95)} · max ${f(q.max)}`;
}

function WhiskerPanel({
  title, metricId, items, digits, suffix, refLine, refLabel,
}: {
  readonly title: string;
  readonly metricId: string;
  readonly items: readonly WhiskerItem[];
  readonly digits: number;
  readonly suffix: string;
  readonly refLine?: number;
  readonly refLabel?: string;
}): ReactElement {
  const [minX, maxX] = collectBounds(items, refLine);
  const plotW = SVG_W - PAD_L - PAD_R;
  const spanX = Math.max(1e-9, maxX - minX);
  const xOf = (v: number): number => PAD_L + Math.max(0, Math.min(1, (v - minX) / spanX)) * plotW;
  const svgH = PAD_T + Math.max(1, items.length) * ROW_H + PAD_B;
  const ticks = [0, 0.5, 1].map((frac) => {
    const val = minX + (maxX - minX) * frac;
    return { x: xOf(val), label: `${val.toFixed(digits)}${suffix}` };
  });

  return (
    <div className="trend-card" data-mc-metric={metricId}>
      <div className="trend-head">
        <strong>{title}</strong>
        <span className="meta">min · p05–p95 · p50 · max</span>
      </div>
      <svg className="forecast-svg" viewBox={`0 0 ${SVG_W} ${svgH}`} role="img" aria-label={`${title} Monte Carlo distribution`}>
        {ticks.map((t, idx) => (
          <g key={`xt-${idx}`}>
            <line x1={t.x} y1={PAD_T} x2={t.x} y2={svgH - PAD_B} stroke="var(--border)" strokeWidth="0.7" strokeDasharray={idx === 0 ? undefined : "2 3"} />
            <text x={t.x} y={svgH - 8} textAnchor={idx === 0 ? "start" : idx === 2 ? "end" : "middle"} fontSize="9.5" fill="var(--muted)">{t.label}</text>
          </g>
        ))}
        {refLine !== undefined && (
          <g>
            <line x1={xOf(refLine)} y1={PAD_T - 4} x2={xOf(refLine)} y2={svgH - PAD_B} stroke="var(--ok)" strokeWidth="1.2" strokeDasharray="4 3" />
            {refLabel && <text x={Math.min(SVG_W - PAD_R, xOf(refLine) - 3)} y={PAD_T - 6} textAnchor="end" fontSize="9" fill="var(--ok)">{refLabel}</text>}
          </g>
        )}
        {items.map((item, idx) => {
          const cy = PAD_T + idx * ROW_H + ROW_H / 2;
          const q = item.quantiles;
          const hasBand = q.min !== null && q.max !== null && q.p05 !== null && q.p95 !== null && q.p50 !== null;
          return (
            <g key={item.key} data-mc-whisker={item.label}>
              <text x={PAD_L - 8} y={cy + 3} textAnchor="end" fontSize="10" fill="var(--text)">{item.label}</text>
              {hasBand ? (
                <>
                  <line x1={xOf(q.min!)} y1={cy} x2={xOf(q.max!)} y2={cy} stroke="var(--muted)" strokeWidth="1.4" />
                  <line x1={xOf(q.min!)} y1={cy - 4} x2={xOf(q.min!)} y2={cy + 4} stroke="var(--muted)" strokeWidth="1.4" />
                  <line x1={xOf(q.max!)} y1={cy - 4} x2={xOf(q.max!)} y2={cy + 4} stroke="var(--muted)" strokeWidth="1.4" />
                  <rect x={xOf(q.p05!)} y={cy - 6} width={Math.max(2, xOf(q.p95!) - xOf(q.p05!))} height={12} rx={2} fill="var(--accent-bg)" stroke="var(--accent)" strokeWidth="1.4" />
                  <circle cx={xOf(q.p50!)} cy={cy} r={3.5} fill="var(--accent)" />
                </>
              ) : (
                <text x={PAD_L + 8} y={cy + 3} fontSize="10" fill="var(--muted)">n/a</text>
              )}
              <title>{buildTooltip(item.label, q, digits, suffix)}</title>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function MonteCarloChart({
  distributions, selectedSeriesId, onSelectSeries,
}: {
  readonly distributions: readonly ModelsMonteCarloDistribution[];
  readonly selectedSeriesId?: string | null;
  readonly onSelectSeries?: (seriesId: string | null) => void;
}): ReactElement | null {
  const [internalSeries, setInternalSeries] = useState<string | null>(null);
  if (distributions.length === 0) return null;

  const seriesIds = [...new Set(distributions.map((d) => d.seriesId))].sort();
  const activeSeries = selectedSeriesId !== undefined ? selectedSeriesId : internalSeries;
  const handleSelectSeries = onSelectSeries ?? setInternalSeries;
  const isCombined = seriesIds.length > 1 && activeSeries === null;
  const targetCov = distributions[0].slaTargetCoveragePct;

  const combinedRows = isCombined ? aggregateMonteCarloByModel(distributions) : [];
  const singleRows = isCombined ? [] : distributions.filter((d) => d.seriesId === (activeSeries ?? seriesIds[0]));

  const primaryItems: WhiskerItem[] = isCombined
    ? combinedRows.map((r) => ({ key: r.modelAlias, label: r.modelAlias, quantiles: r.wql }))
    : singleRows.map((d) => ({
      key: `${d.seriesId}-${d.modelAlias}-${d.horizonSeconds}-${d.targetQuantile}`,
      label: d.modelAlias,
      quantiles: d.pinballKw,
    }));
  const coverageItems: WhiskerItem[] = isCombined
    ? combinedRows.map((r) => ({ key: r.modelAlias, label: r.modelAlias, quantiles: r.coverage }))
    : singleRows.map((d) => ({
      key: `${d.seriesId}-${d.modelAlias}-${d.horizonSeconds}-${d.targetQuantile}`,
      label: d.modelAlias,
      quantiles: d.coveragePct,
    }));

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Monte Carlo Trial Distributions</h2>
          <p className="meta">
            Synthetic stress trial spread (min – p05 – p50 – p95 – max) · SLA target ≥ {targetCov.toFixed(1)}% coverage
            {isCombined ? " · equal-weighted across series" : ""}
          </p>
        </div>
        <div className="filter-bar">
          {seriesIds.length > 1 && (
            <div className="segmented" role="group" aria-label="Monte Carlo series">
              <button type="button" className={`seg-btn ${activeSeries === null ? "seg-btn--active" : ""}`} aria-pressed={activeSeries === null} onClick={() => handleSelectSeries(null)}>
                All Series (Combined)
              </button>
              {seriesIds.map((sid) => (
                <button key={sid} type="button" className={`seg-btn mono ${activeSeries === sid ? "seg-btn--active" : ""}`} aria-pressed={activeSeries === sid} onClick={() => handleSelectSeries(sid)}>
                  {sid}
                </button>
              ))}
            </div>
          )}
          <span className="pill mono">{distributions[0].trialCount} trials</span>
        </div>
      </div>
      <div className="pill-row">
        {isCombined
          ? combinedRows.map((r) => (
            <span key={r.modelAlias} className={slaBadgeClass(r.slaPassRatePct)} data-mc-sla-badge="1">
              <span className="mono">{r.modelAlias}</span>: {r.slaPassCount}/{r.trialCount} ({r.slaPassRatePct.toFixed(1)}%) SLA ≥ {r.slaTargetCoveragePct.toFixed(1)}%
            </span>
          ))
          : singleRows.map((d) => (
            <span
              key={`${d.seriesId}-${d.modelAlias}-${d.horizonSeconds}-${d.targetQuantile}`}
              className={slaBadgeClass(d.slaPassRatePct)}
              data-mc-sla-badge="1"
            >
              <span className="mono">{d.modelAlias}</span>: {d.slaPassCount}/{d.trialCount} ({d.slaPassRatePct.toFixed(1)}%) SLA ≥ {d.slaTargetCoveragePct.toFixed(1)}%
            </span>
          ))}
      </div>
      <div className="split-grid">
        {isCombined ? (
          <WhiskerPanel title="Combined wQL (%)" metricId="wql" items={primaryItems} digits={3} suffix="%" />
        ) : (
          <WhiskerPanel title="Pinball Loss (kW)" metricId="pinball" items={primaryItems} digits={3} suffix=" kW" />
        )}
        <WhiskerPanel title="Coverage (%)" metricId="coverage" items={coverageItems} digits={2} suffix="%" refLine={targetCov} refLabel={`SLA ${targetCov.toFixed(1)}%`} />
      </div>
    </section>
  );
}
