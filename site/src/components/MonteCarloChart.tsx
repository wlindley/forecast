/**
 * Accessible zero-dependency SVG range/whisker chart for Monte Carlo trial
 * distributions (`min` – `p05` – `p50` – `p95` – `max`) across models.
 *
 * User docs:
 *   Renders side-by-side Pinball Loss (kW) and Coverage (%) horizontal whisker
 *   panels plus per-model SLA pass-rate badges (`slaPassCount / trialCount`,
 *   `slaPassRatePct` vs `slaTargetCoveragePct`). Returns `null` when empty.
 *
 * Maintainer docs:
 *   Depends strictly on `../data/types`. Uses `:root` CSS custom properties
 *   exclusively; pure scale helpers keep geometry deterministic and readable.
 */
import type { ReactElement } from "react";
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

function formatAxisTick(v: number, digits: number, suffix: string): string {
  return `${v.toFixed(digits)}${suffix}`;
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
    return { x: xOf(val), label: formatAxisTick(val, digits, suffix) };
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
  distributions,
}: {
  readonly distributions: readonly ModelsMonteCarloDistribution[];
}): ReactElement | null {
  if (distributions.length === 0) return null;
  const targetCov = distributions[0].slaTargetCoveragePct;
  const pinballItems: WhiskerItem[] = distributions.map((d) => ({
    key: `${d.seriesId}-${d.modelAlias}-${d.horizonSeconds}-${d.targetQuantile}`,
    label: d.modelAlias,
    quantiles: d.pinballKw,
  }));
  const coverageItems: WhiskerItem[] = distributions.map((d) => ({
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
          </p>
        </div>
        <span className="pill mono">{distributions[0].trialCount} trials</span>
      </div>
      <div className="pill-row">
        {distributions.map((d) => (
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
        <WhiskerPanel title="Pinball Loss (kW)" metricId="pinball" items={pinballItems} digits={3} suffix=" kW" />
        <WhiskerPanel title="Coverage (%)" metricId="coverage" items={coverageItems} digits={2} suffix="%" refLine={targetCov} refLabel={`SLA ${targetCov.toFixed(1)}%`} />
      </div>
    </section>
  );
}
