/**
 * Runtime JSON validator for `pipeline_health` section payloads.
 *
 * User docs:
 *   Import `parsePipelineHealthPayload` from `./validators` to validate live
 *   `pipeline_health.json` payloads before rendering `PipelineHealthPage`.
 *
 * Maintainer docs:
 *   Depends on `./jsonPrimitives`, `./pipelineHealthTypes`, and `./types`.
 *   Mirrors `forecast_data/pipeline_health.py` strictly and rejects redacted
 *   keys (`bucketUri`/`bucket_uri`/`detail`) if accidentally emitted.
 */
import { asArr, asObj, optFin, reqEnum, reqFin, reqInt, reqStr } from "./jsonPrimitives";
import type {
  PipelineBackupRecord,
  PipelineBackupsPayload,
  PipelineCompletenessWindow,
  PipelineDailyCompletenessSeries,
  PipelineDailyPoint,
  PipelineHealthPayload,
  PipelineHealthStatus,
  PipelineIngestRunRow,
  PipelineIngestRunsPayload,
  PipelineReconciliationAuditRow,
  PipelineReconciliationPayload,
  PipelineReconciliationSourceSummary,
  PipelineRunSummaryCounts,
  PipelineSlaConfig,
  PipelineSourceHealth,
  PipelineSourceMode,
  PipelineWindowKey,
} from "./pipelineHealthTypes";
import { SchemaValidationError } from "./types";

const HEALTH_STATUSES: readonly PipelineHealthStatus[] = ["ok", "warn", "stale", "pending"];
const SOURCE_MODES: readonly PipelineSourceMode[] = ["live", "reconciled_only"];
const WINDOW_KEYS: readonly PipelineWindowKey[] = ["24h", "7d", "30d"];
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const HEX_PREFIX_RE = /^[0-9a-f]{7,64}$/;

function optNonNegInt(o: Record<string, unknown>, k: string): number | null {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) {
    throw new SchemaValidationError(`${k} must be a non-negative integer or null`);
  }
  return v;
}

function reqIsoDate(o: Record<string, unknown>, k: string): string {
  const val = reqStr(o, k);
  if (!ISO_DATE_RE.test(val)) throw new SchemaValidationError(`${k} must match YYYY-MM-DD`);
  return val;
}

function parseSlaConfig(raw: unknown): PipelineSlaConfig {
  const o = asObj(raw, "slas");
  return {
    liveWarnSeconds: reqInt(o, "liveWarnSeconds", 1),
    liveStaleSeconds: reqInt(o, "liveStaleSeconds", 1),
    reconciledWarnSeconds: reqInt(o, "reconciledWarnSeconds", 1),
    reconciledStaleSeconds: reqInt(o, "reconciledStaleSeconds", 1),
    backupWarnSeconds: reqInt(o, "backupWarnSeconds", 1),
    backupStaleSeconds: reqInt(o, "backupStaleSeconds", 1),
  };
}

function parseCompletenessWindow(raw: unknown, label: string): PipelineCompletenessWindow {
  const o = asObj(raw, label);
  return {
    expectedSlots: reqInt(o, "expectedSlots", 0),
    validSlots: reqInt(o, "validSlots", 0),
    completenessPct: reqFin(o, "completenessPct", 0, 100),
    activeEntities: reqFin(o, "activeEntities", 0),
    meanKw: optFin(o, "meanKw"),
    maxKw: optFin(o, "maxKw"),
  };
}

function parseSourceHealth(raw: unknown): PipelineSourceHealth {
  const o = asObj(raw, "source");
  const compObj = asObj(o.completeness, "source.completeness");
  const completeness = {} as Record<PipelineWindowKey, PipelineCompletenessWindow>;
  for (const key of WINDOW_KEYS) {
    completeness[key] = parseCompletenessWindow(compObj[key], `completeness.${key}`);
  }
  return {
    sourceId: reqStr(o, "sourceId"),
    displayName: reqStr(o, "displayName"),
    mode: reqEnum(o, "mode", SOURCE_MODES),
    healthStatus: reqEnum(o, "healthStatus", HEALTH_STATUSES),
    earliestUtc: optNonNegInt(o, "earliestUtc"),
    latestUtc: optNonNegInt(o, "latestUtc"),
    lagSeconds: optNonNegInt(o, "lagSeconds"),
    warnAfterSeconds: reqInt(o, "warnAfterSeconds", 1),
    staleAfterSeconds: reqInt(o, "staleAfterSeconds", 1),
    observationCount: reqInt(o, "observationCount", 0),
    entityCount: reqInt(o, "entityCount", 0),
    completeness,
  };
}

function parseDailyPoint(raw: unknown): PipelineDailyPoint {
  const o = asObj(raw, "dailyPoint");
  return {
    date: reqIsoDate(o, "date"),
    expectedSlots: reqInt(o, "expectedSlots", 1),
    validSlots: reqInt(o, "validSlots", 0),
    completenessPct: reqFin(o, "completenessPct", 0, 100),
    activeEntities: reqFin(o, "activeEntities", 0),
  };
}

function parseDailySeries(raw: unknown): PipelineDailyCompletenessSeries {
  const o = asObj(raw, "dailyCompletenessSeries");
  return {
    sourceId: reqStr(o, "sourceId"),
    displayName: reqStr(o, "displayName"),
    days: asArr(o.days, "dailyCompletenessSeries.days").map(parseDailyPoint),
  };
}

function parseReconciliationSource(raw: unknown): PipelineReconciliationSourceSummary {
  const o = asObj(raw, "reconciliation.source");
  return {
    sourceId: reqStr(o, "sourceId"),
    auditDays: reqInt(o, "auditDays", 0),
    latestTradingDate: reqIsoDate(o, "latestTradingDate"),
    latestReconciledUtc: reqInt(o, "latestReconciledUtc", 0),
    totalMatchedSlots: reqInt(o, "totalMatchedSlots", 0),
    totalMissingLiveSlots: reqInt(o, "totalMissingLiveSlots", 0),
    meanAbsDiffKw: optFin(o, "meanAbsDiffKw", 0),
    maxAbsDiffKw: optFin(o, "maxAbsDiffKw", 0),
  };
}

function parseAuditRow(raw: unknown): PipelineReconciliationAuditRow {
  const o = asObj(raw, "reconciliation.audit");
  return {
    source: reqStr(o, "source"),
    tradingDate: reqIsoDate(o, "tradingDate"),
    reconciledUtc: reqInt(o, "reconciledUtc", 0),
    matchedSlots: reqInt(o, "matchedSlots", 0),
    missingLiveSlots: reqInt(o, "missingLiveSlots", 0),
    meanAbsDiffKw: optFin(o, "meanAbsDiffKw", 0),
    maxAbsDiffKw: optFin(o, "maxAbsDiffKw", 0),
  };
}

function parseReconciliation(raw: unknown): PipelineReconciliationPayload {
  const o = asObj(raw, "reconciliation");
  return {
    sources: asArr(o.sources, "reconciliation.sources").map(parseReconciliationSource),
    recentAudits: asArr(o.recentAudits, "reconciliation.recentAudits").map(parseAuditRow),
  };
}

function parseRunCounts(raw: unknown, label: string): PipelineRunSummaryCounts {
  const o = asObj(raw, label);
  return {
    total: reqInt(o, "total", 0),
    ok: reqInt(o, "ok", 0),
    error: reqInt(o, "error", 0),
    running: reqInt(o, "running", 0),
  };
}

function parseIngestRunRow(raw: unknown): PipelineIngestRunRow {
  const o = asObj(raw, "ingestRun");
  if ("detail" in o) {
    throw new SchemaValidationError("ingestRun must not expose raw detail field");
  }
  return {
    runId: reqInt(o, "runId", 1),
    command: reqStr(o, "command"),
    source: reqStr(o, "source"),
    startedUtc: reqInt(o, "startedUtc", 0),
    finishedUtc: optNonNegInt(o, "finishedUtc"),
    durationSeconds: optNonNegInt(o, "durationSeconds"),
    status: reqStr(o, "status"),
    rowsWritten: reqInt(o, "rowsWritten", 0),
  };
}

function parseIngestRuns(raw: unknown): PipelineIngestRunsPayload {
  const o = asObj(raw, "ingestRuns");
  return {
    summary24h: parseRunCounts(o.summary24h, "ingestRuns.summary24h"),
    summary7d: parseRunCounts(o.summary7d, "ingestRuns.summary7d"),
    recent: asArr(o.recent, "ingestRuns.recent").map(parseIngestRunRow),
  };
}

function parseBackupRecord(raw: unknown): PipelineBackupRecord {
  const o = asObj(raw, "backup");
  if ("bucketUri" in o || "bucket_uri" in o) {
    throw new SchemaValidationError("backup must not expose GCS bucketUri");
  }
  const sha = reqStr(o, "manifestSha256Prefix");
  if (!HEX_PREFIX_RE.test(sha)) {
    throw new SchemaValidationError("manifestSha256Prefix must be hex");
  }
  return {
    snapshotId: reqStr(o, "snapshotId"),
    createdUtc: reqInt(o, "createdUtc", 0),
    ageSeconds: reqInt(o, "ageSeconds", 0),
    fileCount: reqInt(o, "fileCount", 0),
    totalBytes: reqInt(o, "totalBytes", 0),
    manifestSha256Prefix: sha,
  };
}

function parseBackups(raw: unknown): PipelineBackupsPayload {
  const o = asObj(raw, "backups");
  return {
    healthStatus: reqEnum(o, "healthStatus", HEALTH_STATUSES),
    warnAfterSeconds: reqInt(o, "warnAfterSeconds", 1),
    staleAfterSeconds: reqInt(o, "staleAfterSeconds", 1),
    totalCount: reqInt(o, "totalCount", 0),
    latest: o.latest === null || o.latest === undefined ? null : parseBackupRecord(o.latest),
    recent: asArr(o.recent, "backups.recent").map(parseBackupRecord),
  };
}

export function parsePipelineHealthPayload(raw: unknown): PipelineHealthPayload {
  const o = asObj(raw, "pipeline_health payload");
  return {
    schemaVersion: reqInt(o, "schemaVersion", 1),
    nowUtc: reqInt(o, "nowUtc", 0),
    slas: parseSlaConfig(o.slas),
    sources: asArr(o.sources, "sources").map(parseSourceHealth),
    dailyCompleteness30d: asArr(o.dailyCompleteness30d, "dailyCompleteness30d").map(parseDailySeries),
    reconciliation: parseReconciliation(o.reconciliation),
    ingestRuns: parseIngestRuns(o.ingestRuns),
    backups: parseBackups(o.backups),
  };
}
