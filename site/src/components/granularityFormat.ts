import type { GranularityMetricKey, GranularitySeriesRow } from "../data/granularityTypes";

export interface MetricCol {
  readonly key: GranularityMetricKey;
  readonly label: string;
  readonly kind: "kw" | "x" | "pct" | "f2" | "f3" | "min";
  readonly tip: string;
}

export const GRANULARITY_COLUMNS: readonly MetricCol[] = [
  { key: "p50", label: "p50 kW", kind: "kw", tip: "Median 5-minute load (kW)" },
  { key: "lf", label: "Load Factor", kind: "f2", tip: "Mean / Max (higher = flatter load)" },
  { key: "cv", label: "CV (5m)", kind: "f3", tip: "5-minute Std / Mean (when mean > 0)" },
  { key: "p95", label: "p95/p50", kind: "x", tip: "95th percentile divided by median" },
  { key: "p99", label: "p99/p50", kind: "x", tip: "99th percentile divided by median" },
  { key: "p999", label: "p99.9/p50", kind: "x", tip: "99.9th percentile divided by median" },
  { key: "peak", label: "Peak/p50", kind: "x", tip: "Maximum divided by median" },
  { key: "tail", label: "Tail Stretch", kind: "f2", tip: "(p99.9 - p50) / (p95 - p50), shift-invariant" },
  { key: "s5", label: "5m Step p95", kind: "pct", tip: "95th pct of |Δ5m| / p50" },
  { key: "r1hUp", label: "1h Ramp p99", kind: "pct", tip: "99th pct of upward 1h ramp / p50" },
  { key: "r1h", label: "r(1h)", kind: "f2", tip: "Lag-1h Pearson autocorrelation" },
  { key: "r24h", label: "r(24h)", kind: "f2", tip: "Lag-24h Pearson autocorrelation" },
  { key: "r2", label: "Diurnal R²", kind: "f2", tip: "Variance explained by local hour-of-day mean" },
  { key: "d24", label: "24h Diff p95", kind: "pct", tip: "95th pct of |y[t] - y[t-24h]| / p50" },
  { key: "comp", label: "Complete %", kind: "pct", tip: "Percent of expected 5m slots present" },
  { key: "gap", label: "Max Gap", kind: "min", tip: "Longest missing gap in minutes" },
  { key: "flat", label: "Flat 5m %", kind: "pct", tip: "Percent of exact 5m pairs with zero change" },
  { key: "neg", label: "Neg %", kind: "pct", tip: "Percent of valid slots with negative load" },
];

export function formatMetricValue(v: number | null, kind: MetricCol["kind"]): string {
  if (v === null || !Number.isFinite(v)) return "—";
  if (kind === "kw") {
    const a = Math.abs(v);
    if (a >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (a >= 10_000) return `${(v / 1_000).toFixed(1)}k`;
    return a >= 100 ? v.toFixed(0) : v.toFixed(1);
  }
  if (kind === "x") return `${v.toFixed(2)}×`;
  if (kind === "pct") return `${v.toFixed(1)}%`;
  if (kind === "min") return `${Math.round(v)}m`;
  if (kind === "f3") return v.toFixed(3);
  return v.toFixed(2);
}

export interface RowFilterOptions {
  readonly search: string;
  readonly minP50: number | null;
  readonly minCompPct: number | null;
  readonly hideEmbedded: boolean;
  readonly hideNegativeMin: boolean;
  readonly sortKey: GranularityMetricKey;
  readonly sortDir: "asc" | "desc";
}

export function filterAndSortRows(rows: readonly GranularitySeriesRow[], opts: RowFilterOptions): readonly GranularitySeriesRow[] {
  const q = opts.search.trim().toLowerCase();
  const filtered = rows.filter((r) => {
    if (opts.hideEmbedded && r.emb) return false;
    if (opts.hideNegativeMin && r.min !== null && r.min < 0) return false;
    if (opts.minP50 !== null && (r.metrics.p50 === null || r.metrics.p50 < opts.minP50)) return false;
    if (opts.minCompPct !== null && (r.metrics.comp === null || r.metrics.comp < opts.minCompPct)) return false;
    return !q || r.key.toLowerCase().includes(q) || r.label.toLowerCase().includes(q);
  });
  const dir = opts.sortDir === "asc" ? 1 : -1;
  return [...filtered].sort((a, b) => {
    const av = a.metrics[opts.sortKey];
    const bv = b.metrics[opts.sortKey];
    if (av === null && bv === null) return a.key.localeCompare(b.key);
    if (av === null) return 1;
    if (bv === null) return -1;
    return av === bv ? a.key.localeCompare(b.key) : (av - bv) * dir;
  });
}
