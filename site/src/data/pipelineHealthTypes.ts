/**
 * Immutable TypeScript domain types for the `pipeline_health` status section.
 *
 * User docs:
 *   Import these interfaces via `./types` when validating or rendering
 *   `data/sections/pipeline_health.json`.
 *
 * Maintainer docs:
 *   Leaf type module (zero runtime imports). Mirrors
 *   `forecast_data/pipeline_health.py` schema v1 strictly.
 */
export type PipelineHealthStatus = "ok" | "warn" | "stale" | "pending";
export type PipelineSourceMode = "live" | "reconciled_only";
export type PipelineWindowKey = "24h" | "7d" | "30d";

export interface PipelineSlaConfig {
  readonly liveWarnSeconds: number;
  readonly liveStaleSeconds: number;
  readonly reconciledWarnSeconds: number;
  readonly reconciledStaleSeconds: number;
  readonly backupWarnSeconds: number;
  readonly backupStaleSeconds: number;
}

export interface PipelineCompletenessWindow {
  readonly expectedSlots: number;
  readonly validSlots: number;
  readonly completenessPct: number;
  readonly activeEntities: number;
  readonly meanKw: number | null;
  readonly maxKw: number | null;
}

export interface PipelineSourceHealth {
  readonly sourceId: string;
  readonly displayName: string;
  readonly mode: PipelineSourceMode;
  readonly healthStatus: PipelineHealthStatus;
  readonly earliestUtc: number | null;
  readonly latestUtc: number | null;
  readonly lagSeconds: number | null;
  readonly warnAfterSeconds: number;
  readonly staleAfterSeconds: number;
  readonly observationCount: number;
  readonly entityCount: number;
  readonly completeness: Readonly<Record<PipelineWindowKey, PipelineCompletenessWindow>>;
}

export interface PipelineDailyPoint {
  readonly date: string;
  readonly expectedSlots: number;
  readonly validSlots: number;
  readonly completenessPct: number;
  readonly activeEntities: number;
}

export interface PipelineDailyCompletenessSeries {
  readonly sourceId: string;
  readonly displayName: string;
  readonly days: readonly PipelineDailyPoint[];
}

export interface PipelineReconciliationSourceSummary {
  readonly sourceId: string;
  readonly auditDays: number;
  readonly latestTradingDate: string;
  readonly latestReconciledUtc: number;
  readonly totalMatchedSlots: number;
  readonly totalMissingLiveSlots: number;
  readonly meanAbsDiffKw: number | null;
  readonly maxAbsDiffKw: number | null;
}

export interface PipelineReconciliationAuditRow {
  readonly source: string;
  readonly tradingDate: string;
  readonly reconciledUtc: number;
  readonly matchedSlots: number;
  readonly missingLiveSlots: number;
  readonly meanAbsDiffKw: number | null;
  readonly maxAbsDiffKw: number | null;
}

export interface PipelineReconciliationPayload {
  readonly sources: readonly PipelineReconciliationSourceSummary[];
  readonly recentAudits: readonly PipelineReconciliationAuditRow[];
}

export interface PipelineRunSummaryCounts {
  readonly total: number;
  readonly ok: number;
  readonly error: number;
  readonly running: number;
}

export interface PipelineIngestRunRow {
  readonly runId: number;
  readonly command: string;
  readonly source: string;
  readonly startedUtc: number;
  readonly finishedUtc: number | null;
  readonly durationSeconds: number | null;
  readonly status: string;
  readonly rowsWritten: number;
}

export interface PipelineIngestRunsPayload {
  readonly summary24h: PipelineRunSummaryCounts;
  readonly summary7d: PipelineRunSummaryCounts;
  readonly recent: readonly PipelineIngestRunRow[];
}

export interface PipelineBackupRecord {
  readonly snapshotId: string;
  readonly createdUtc: number;
  readonly ageSeconds: number;
  readonly fileCount: number;
  readonly totalBytes: number;
  readonly manifestSha256Prefix: string;
}

export interface PipelineBackupsPayload {
  readonly healthStatus: PipelineHealthStatus;
  readonly warnAfterSeconds: number;
  readonly staleAfterSeconds: number;
  readonly totalCount: number;
  readonly latest: PipelineBackupRecord | null;
  readonly recent: readonly PipelineBackupRecord[];
}

export interface PipelineHealthPayload {
  readonly schemaVersion: number;
  readonly nowUtc: number;
  readonly slas: PipelineSlaConfig;
  readonly sources: readonly PipelineSourceHealth[];
  readonly dailyCompleteness30d: readonly PipelineDailyCompletenessSeries[];
  readonly reconciliation: PipelineReconciliationPayload;
  readonly ingestRuns: PipelineIngestRunsPayload;
  readonly backups: PipelineBackupsPayload;
}
