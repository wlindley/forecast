export type GranularityWindowKey = "7d" | "30d";
export type GranularityMetricKey =
  | "p50" | "lf" | "neg" | "comp" | "gap" | "flat"
  | "cv" | "p95" | "p99" | "p999" | "peak" | "tail"
  | "s5" | "r1hUp" | "r1h" | "r24h" | "r2" | "d24";

export const GRANULARITY_METRIC_KEYS: readonly GranularityMetricKey[] = [
  "p50", "lf", "neg", "comp", "gap", "flat",
  "cv", "p95", "p99", "p999", "peak", "tail",
  "s5", "r1hUp", "r1h", "r24h", "r2", "d24",
];

export type MetricTriplet = readonly [number | null, number | null, number | null];

export interface GranularitySeriesRow {
  readonly key: string;
  readonly label: string;
  readonly emb: boolean;
  readonly actMin: number;
  readonly actMax: number;
  readonly min: number | null;
  readonly metrics: Readonly<Record<GranularityMetricKey, number | null>>;
}

export interface GranularityLevelOverview {
  readonly total: number;
  readonly eligible: number;
  readonly incomplete: number;
  readonly negP50: number;
  readonly embedded: number;
  readonly metrics: Readonly<Record<GranularityMetricKey, MetricTriplet>>;
}

export interface GranularityLevelWindow {
  readonly overview: GranularityLevelOverview;
  readonly rows: readonly GranularitySeriesRow[];
}

export interface GranularityLevelBlock {
  readonly level: string;
  readonly label: string;
  readonly guarded: boolean;
  readonly windows: Readonly<Partial<Record<GranularityWindowKey, GranularityLevelWindow>>>;
  readonly traces: Readonly<Record<string, readonly (number | null)[]>>;
}

export interface GranularitySourceBlock {
  readonly sourceId: string;
  readonly displayName: string;
  readonly timezone: string;
  readonly attribution: string;
  readonly allowPublicEntityIds: boolean;
  readonly defaultLevel: string;
  readonly levels: readonly GranularityLevelBlock[];
}

export interface GranularityWindowBounds {
  readonly startUtc: number;
  readonly endUtc: number;
}

export interface GranularityTraceGrid {
  readonly startUtc: number;
  readonly stepSeconds: number;
  readonly count: number;
}

export interface DataGranularityPayload {
  readonly schemaVersion: number;
  readonly anchorUtc: number;
  readonly windows: Readonly<Record<GranularityWindowKey, GranularityWindowBounds>>;
  readonly traceGrid: GranularityTraceGrid;
  readonly sources: readonly GranularitySourceBlock[];
}
