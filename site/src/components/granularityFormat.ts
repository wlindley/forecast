import type { GranularityMetricKey, GranularitySeriesRow } from "../data/granularityTypes";

export interface MetricCol {
  readonly key: GranularityMetricKey;
  readonly label: string;
  readonly kind: "kw" | "x" | "pct" | "f2" | "min";
}

export const GRANULARITY_COLUMNS: readonly MetricCol[] = [
  { key: "p50", label: "p50 kW", kind: "kw" },
  { key: "lf", label: "Load Fac", kind: "f2" },
  { key: "cv", label: "CV", kind: "f2" },
  { key: "p95", label: "p95/p50", kind: "x" },
  { key: "p99", label: "p99/p50", kind: "x" },
  { key: "p999", label: "p99.9/p50", kind: "x" },
  { key: "peak", label: "Peak/p50", kind: "x" },
  { key: "tail", label: "Tail", kind: "x" },
  { key: "s5", label: "5m Step", kind: "pct" },
  { key: "r1hUp", label: "1h Up", kind: "pct" },
  { key: "r1h", label: "1h Ramp", kind: "pct" },
  { key: "r24h", label: "24h Δ", kind: "pct" },
  { key: "r2", label: "Diurnal R²", kind: "f2" },
  { key: "d24", label: "24h Corr", kind: "f2" },
  { key: "comp", label: "Complete", kind: "pct" },
  { key: "gap", label: "Max Gap", kind: "min" },
  { key: "flat", label: "Flatline", kind: "pct" },
  { key: "neg", label: "Neg %", kind: "pct" },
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
  if (kind === "pct") return `${(v * 100).toFixed(1)}%`;
  if (kind === "min") return `${Math.round(v)}m`;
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
    if (opts.minCompPct !== null && (r.metrics.comp === null || r.metrics.comp * 100 < opts.minCompPct)) return false;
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
