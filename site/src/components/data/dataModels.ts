import type { GranularityMetricKey } from "../../data/granularityTypes";
import type {
  HistoryPoint,
  PipelineDailyPoint,
  PipelineHealthPayload,
  PipelineHealthStatus,
  PipelineSourceHealth,
} from "../../data/types";
import { formatLocalIsoDate } from "../../data/timeFormat";
import { GRANULARITY_COLUMNS, type MetricCol } from "../granularityFormat";

export type DataTabId = "slas" | "explorer";
export type ExplorerPresetId = "core" | "tails" | "seasonality" | "quality";

export interface PresetSpec {
  readonly id: ExplorerPresetId;
  readonly label: string;
  readonly keys: readonly GranularityMetricKey[];
}

export const EXPLORER_PRESETS: readonly PresetSpec[] = [
  { id: "core", label: "Core", keys: ["p50", "lf", "cv", "p999", "r1hUp"] },
  { id: "tails", label: "Tails & Ramps", keys: ["p95", "p99", "p999", "peak", "tail"] },
  { id: "seasonality", label: "Seasonality", keys: ["s5", "r1h", "r24h", "r2", "d24"] },
  { id: "quality", label: "Data Quality", keys: ["comp", "gap", "flat", "neg"] },
];

export const EXPLORER_ROW_CAP = 15;

export function resolveDataTab(query: Readonly<Record<string, string>>): DataTabId {
  return query.tab === "explorer" ? "explorer" : "slas";
}

export function resolveExplorerPreset(raw: string | undefined): ExplorerPresetId {
  if (raw === "tails" || raw === "seasonality" || raw === "quality") return raw;
  return "core";
}

export function columnsForPreset(preset: ExplorerPresetId): readonly MetricCol[] {
  const spec = EXPLORER_PRESETS.find((p) => p.id === preset) ?? EXPLORER_PRESETS[0];
  const byKey = new Map<GranularityMetricKey, MetricCol>(GRANULARITY_COLUMNS.map((c) => [c.key, c]));
  return spec.keys.map((k) => byKey.get(k)).filter((c): c is MetricCol => c !== undefined);
}

export function normalizeExplorerQuery(query: Readonly<Record<string, string>>): Readonly<Record<string, string>> {
  return {
    ...query,
    win: query.win ?? query.window ?? "30d",
    refSrc: query.refSrc ?? "",
    src: query.src ?? query.source ?? "",
    level: query.level ?? query.gran ?? "",
    key: query.key ?? query.entity ?? "",
  };
}

export function formatPipelineDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  if (seconds < 86400) return `${(seconds / 3600).toFixed(1)}h`;
  return `${(seconds / 86400).toFixed(1)}d`;
}

export function formatBackupBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function pipelinePillClass(status: PipelineHealthStatus | string): string {
  if (status === "ok") return "pill pill--ok";
  if (status === "warn") return "pill pill--warn";
  if (status === "stale" || status === "error") return "pill pill--err";
  return "pill pill--muted";
}

export function statusGlyph(status: PipelineHealthStatus | string): string {
  if (status === "ok") return "✓";
  if (status === "warn") return "▲";
  if (status === "stale" || status === "error") return "✕";
  return "•";
}

export function completenessBarTone(pct: number): string {
  if (pct >= 98) return "bar-fill--ok";
  if (pct >= 90) return "bar-fill--warn";
  return "bar-fill--err";
}

export function classifyBackupAge(
  ageSeconds: number | null,
  warnAfterSeconds: number,
  staleAfterSeconds: number,
): PipelineHealthStatus {
  if (ageSeconds === null || !Number.isFinite(ageSeconds)) return "pending";
  if (ageSeconds >= staleAfterSeconds) return "stale";
  if (ageSeconds >= warnAfterSeconds) return "warn";
  return "ok";
}

export function autoZoomCompletenessBounds(days: readonly PipelineDailyPoint[]): readonly [number, number] {
  if (days.length === 0) return [90, 100];
  const minVal = Math.min(...days.map((d) => Math.max(0, Math.min(100, d.completenessPct))));
  if (minVal >= 90) return [90, 100];
  return [Math.max(0, Math.floor((minVal - 2) / 5) * 5), 100];
}

export interface BackupHistoryRow {
  readonly label: string;
  readonly timestamp: string;
  readonly ageSeconds: number;
  readonly hours: number;
  readonly status: PipelineHealthStatus;
}

export function extractBackupHistory(
  history: readonly HistoryPoint[],
  warnAfterSeconds: number,
  staleAfterSeconds: number,
  timeZone?: string,
): readonly BackupHistoryRow[] {
  const out: BackupHistoryRow[] = [];
  for (const pt of history) {
    const raw = pt.metrics.backupAgeSeconds;
    if (typeof raw !== "number" || !Number.isFinite(raw)) continue;
    out.push({
      label: formatLocalIsoDate(pt.timestamp, timeZone),
      timestamp: pt.timestamp,
      ageSeconds: raw,
      hours: raw / 3600,
      status: classifyBackupAge(raw, warnAfterSeconds, staleAfterSeconds),
    });
  }
  return out;
}

export interface PipelineKpiSummary {
  readonly healthyFeeds: number;
  readonly totalFeeds: number;
  readonly feedsTone: "ok" | "warn" | "err";
  readonly worstComp24hPct: number | null;
  readonly worstComp24hSource: string;
  readonly compTone: "ok" | "warn" | "err";
  readonly backupAgeSeconds: number | null;
  readonly backupStatus: PipelineHealthStatus;
  readonly pollErrors24h: number;
  readonly pollTotal24h: number;
  readonly pollOk24h: number;
}

function worstSource24h(sources: readonly PipelineSourceHealth[]): PipelineSourceHealth | null {
  let worst: PipelineSourceHealth | null = null;
  for (const src of sources) {
    if (!worst || src.completeness["24h"].completenessPct < worst.completeness["24h"].completenessPct) worst = src;
  }
  return worst;
}

export function summarizePipelineKpis(data: PipelineHealthPayload): PipelineKpiSummary {
  const healthyFeeds = data.sources.filter((s) => s.healthStatus === "ok").length;
  const feedsTone = data.sources.some((s) => s.healthStatus === "stale") ? "err" : data.sources.some((s) => s.healthStatus === "warn") ? "warn" : "ok";
  const worst = worstSource24h(data.sources);
  const worstPct = worst ? worst.completeness["24h"].completenessPct : null;
  const compTone = worstPct === null ? "ok" : worstPct < 90 ? "err" : worstPct < 98 ? "warn" : "ok";
  const backupAge = data.backups.latest?.ageSeconds ?? null;
  const backupStatus = data.backups.latest
    ? classifyBackupAge(backupAge, data.backups.warnAfterSeconds, data.backups.staleAfterSeconds)
    : data.backups.healthStatus;
  return {
    healthyFeeds, totalFeeds: data.sources.length, feedsTone,
    worstComp24hPct: worstPct, worstComp24hSource: worst?.displayName ?? "—", compTone,
    backupAgeSeconds: backupAge, backupStatus,
    pollErrors24h: data.ingestRuns.summary24h.error,
    pollTotal24h: data.ingestRuns.summary24h.total,
    pollOk24h: data.ingestRuns.summary24h.ok,
  };
}
